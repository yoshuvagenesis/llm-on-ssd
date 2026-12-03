//! How much RAM the engine may plan with when the user does not say (`--ram-gb`): the machine's free
//! memory and, inside a container, the container's memory limit, minus some headroom for the system.
//!
//! The engine used to assume 7 GB. On an 8 GB machine that already uses a gigabyte or two for the system
//! and other programs, 7 GB can mean swapping, which is far slower than a smaller expert cache.

use std::fs;
use std::path::PathBuf;

/// Left for the operating system, other programs and what the engine allocates outside its plan.
pub const HEADROOM: u64 = 800_000_000;
/// Automatic mode never plans with more than this (the default the engine always had). Ask for more with `--ram-gb`.
pub const AUTO_MAX: u64 = 7_000_000_000;

/// "MemAvailable:   5678900 kB" in /proc/meminfo, in bytes.
pub fn parse_meminfo_available(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb * 1024)
}

/// The path of this process in the cgroup v2 hierarchy ("0::/system.slice/x.service").
pub fn parse_cgroup_path(text: &str) -> Option<String> {
    text.lines().find_map(|l| l.strip_prefix("0::")).map(|p| p.trim().to_string())
}

/// A cgroup limit or usage file: a number, or "max" (no limit).
pub fn parse_limit(text: &str) -> Option<u64> {
    let t = text.trim();
    if t == "max" {
        return None;
    }
    let v: u64 = t.parse().ok()?;
    if v >= 1 << 60 {
        return None; // cgroup v1 writes a huge number for "unlimited"
    }
    Some(v)
}

/// One counter of a cgroup `memory.stat` file ("inactive_file 123456"), in bytes.
pub fn parse_stat_field(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        if it.next()? == key { it.next()?.parse().ok() } else { None }
    })
}

/// What a cgroup is really using: `memory.current` / `usage_in_bytes` include the page cache, and the cache of files that were
/// read once (the 42 GB of packs after their checksums, say) is given back the moment something needs the memory. Counting it
/// would make a container that has just read its packs look full. Like the usual "working set", subtract the inactive file cache.
pub fn working_set(usage: u64, stat: Option<&str>, inactive_key: &str) -> u64 {
    let inactive = stat.and_then(|t| parse_stat_field(t, inactive_key)).unwrap_or(0);
    usage.saturating_sub(inactive)
}

fn read_u64(path: &PathBuf) -> Option<u64> {
    parse_limit(&fs::read_to_string(path).ok()?)
}

/// What this process's cgroup (and its parents) still allows, or None if nothing limits it.
fn cgroup_free() -> Option<u64> {
    let root = PathBuf::from("/sys/fs/cgroup");
    let path = parse_cgroup_path(&fs::read_to_string("/proc/self/cgroup").ok()?).unwrap_or_default();
    let mut dir = root.join(path.trim_start_matches('/'));
    let mut best: Option<u64> = None;
    for _ in 0..16 {
        if let Some(max) = read_u64(&dir.join("memory.max")) {
            let cur = read_u64(&dir.join("memory.current")).unwrap_or(0);
            let stat = fs::read_to_string(dir.join("memory.stat")).ok();
            let free = max.saturating_sub(working_set(cur, stat.as_deref(), "inactive_file"));
            best = Some(best.map_or(free, |b| b.min(free)));
        }
        if dir == root || !dir.pop() {
            break;
        }
    }
    if best.is_none() {
        // cgroup v1
        let lim = read_u64(&PathBuf::from("/sys/fs/cgroup/memory/memory.limit_in_bytes"));
        let usage = read_u64(&PathBuf::from("/sys/fs/cgroup/memory/memory.usage_in_bytes")).unwrap_or(0);
        let stat = fs::read_to_string("/sys/fs/cgroup/memory/memory.stat").ok();
        let used = working_set(usage, stat.as_deref(), "total_inactive_file");
        best = lim.map(|l| l.saturating_sub(used));
    }
    best
}

/// The plan: the smaller of the machine's available memory and the container's room, minus headroom,
/// at most AUTO_MAX. Returns (bytes, explanation).
pub fn plan(machine_available: Option<u64>, container_free: Option<u64>) -> Option<(u64, String)> {
    let (avail, what) = match (machine_available, container_free) {
        (Some(m), Some(c)) if c < m => (c, "this container's memory limit"),
        (Some(m), _) => (m, "free memory on this machine"),
        (None, Some(c)) => (c, "this container's memory limit"),
        (None, None) => return None,
    };
    let cap = avail.saturating_sub(HEADROOM).min(AUTO_MAX);
    Some((cap, format!("automatic: {:.1} GB {what} minus {:.1} GB for the system{}",
        avail as f64 / 1e9, HEADROOM as f64 / 1e9, if avail.saturating_sub(HEADROOM) > AUTO_MAX { ", at most 7 GB" } else { "" })))
}

/// The automatic RAM cap in GB for this machine (None if the system gives no information).
pub fn auto_ram_gb() -> Option<(f64, String)> {
    let machine = fs::read_to_string("/proc/meminfo").ok().and_then(|t| parse_meminfo_available(&t));
    let (bytes, why) = plan(machine, cgroup_free())?;
    Some((bytes as f64 / 1e9, why))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_meminfo() {
        let t = "MemTotal:        7279000 kB\nMemFree:          200000 kB\nMemAvailable:    5678900 kB\n";
        assert_eq!(parse_meminfo_available(t), Some(5678900 * 1024));
        assert_eq!(parse_meminfo_available("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn reads_cgroup_files() {
        assert_eq!(parse_cgroup_path("0::/system.slice/ollama.service\n"), Some("/system.slice/ollama.service".into()));
        assert_eq!(parse_cgroup_path("12:memory:/x\n"), None);
        assert_eq!(parse_limit("max\n"), None);
        assert_eq!(parse_limit("7516192768\n"), Some(7516192768));
        assert_eq!(parse_limit("9223372036854771712\n"), None); // cgroup v1 "no limit"
        assert_eq!(parse_limit("garbage"), None);
    }

    #[test]
    fn page_cache_is_not_counted_as_used() {
        // a 7 GB container whose memory.current is 6.9 GB, of which 6.4 GB is cache nobody needs: 6.5 GB are really free
        let stat = "anon 400000000\nfile 6500000000\nactive_file 100000000\ninactive_file 6400000000\nshmem 0\n";
        assert_eq!(parse_stat_field(stat, "inactive_file"), Some(6_400_000_000));
        assert_eq!(parse_stat_field(stat, "file"), Some(6_500_000_000), "a key is matched whole, not by prefix");
        assert_eq!(parse_stat_field(stat, "total_inactive_file"), None);
        assert_eq!(working_set(6_900_000_000, Some(stat), "inactive_file"), 500_000_000);
        let free = 7_000_000_000u64.saturating_sub(working_set(6_900_000_000, Some(stat), "inactive_file"));
        assert_eq!(free, 6_500_000_000);
        // a missing or unreadable memory.stat falls back to the plain number; never underflows
        assert_eq!(working_set(6_900_000_000, None, "inactive_file"), 6_900_000_000);
        assert_eq!(working_set(100, Some("inactive_file 500\n"), "inactive_file"), 0);
        // cgroup v1 names it total_inactive_file
        assert_eq!(working_set(1000, Some("cache 900\ntotal_inactive_file 800\n"), "total_inactive_file"), 200);
    }

    #[test]
    fn plans_below_the_machine_and_container() {
        // 8 GB machine, 6.5 GB free: 6.5 - 0.8 = 5.7
        let (b, why) = plan(Some(6_500_000_000), None).unwrap();
        assert_eq!(b, 5_700_000_000);
        assert!(why.contains("machine"));
        // a container limit below the machine's free memory wins
        let (b, why) = plan(Some(6_500_000_000), Some(3_000_000_000)).unwrap();
        assert_eq!(b, 2_200_000_000);
        assert!(why.contains("container"));
        // lots of RAM: capped at 7 GB
        let (b, why) = plan(Some(30_000_000_000), None).unwrap();
        assert_eq!(b, AUTO_MAX);
        assert!(why.contains("at most 7 GB"));
        // almost nothing free: zero, not a wrapped-around number
        assert_eq!(plan(Some(500_000_000), None).unwrap().0, 0);
        assert!(plan(None, None).is_none());
    }
}

# Testing the release packs on a real N5105 NAS with Portainer

Everything runs in one container and one named volume. Nothing is written to a host folder, nothing is installed on the NAS. At the end
you remove the stack, the volume and the image, and nothing is left. Needs about 45 GB free on the volume's drive (it must be the NVMe
drive: the engine reads experts straight from it), 7 GB of RAM for the container, and internet on the NAS for the build (Rust image,
about 1.5 GB, removed again afterwards).

## Before you start (write these down, so cleaning up cannot remove anything of yours)
- Portainer > Images: which images exist now (especially `rust:1-slim-bookworm` and `debian:bookworm-slim`, if you built `moe-bench` before).
- Portainer > Volumes: which volumes exist now.
- Portainer > Home > your environment: the free space (or `df -h` on the NAS).
- Where Docker keeps its volumes: Portainer > Host > Docker root dir (or `docker info | grep "Docker Root Dir"`); `df -h` of that path must show the NVMe drive.

## 1. Get the packs onto a machine that can serve them
On the machine that has the release folder (`release/qwen3.6-35b-a3b/`), run `python3 -m http.server 8000 --directory release/qwen3.6-35b-a3b`
(Ctrl-C when the test has downloaded them). Nothing else is needed; the NAS pulls the files itself.

## 2. Build the image (about 5-10 minutes on an N5105)
Portainer > Images > **Build a new image** > name `moe-n5105-test:latest` > **Upload** > choose `release/n5105-test-bundle.tar.gz` > **Build the image**.
(Make the bundle with `sh scripts/make_n5105_test_bundle.sh`. It is 130 KB: the engine source, the benchmark script, a text file, the Dockerfile.)

## 3. Run it
Portainer > Stacks > **Add stack** > name `moe-n5105-test` > Web editor > paste `docker-compose.yml` (set `PACK_SERVER`) > **Deploy the stack**.
The container downloads the packs into the volume (42 GB: about 7 minutes on gigabit), checks their SHA-256, then runs the benchmark on the fast pack and
the quality pack (about 5 minutes each). Watch: Containers > `moe-n5105-test` > **Logs**. It exits by itself when it is done.
Keep the NAS otherwise idle while it runs.

## 4. Send back the log
Copy the whole Logs text (it contains the CPU model, RAM size, drive model, link speed and the speed lines; no personal data).
Lines to look at: `SSD reads: direct (no OS cache)` (if it says buffered, the volume is not on a drive that allows direct reads and the numbers are not comparable),
`prefill:` and `decode:` tokens per second, and `heat:`.

## 5. Clean up (nothing is left afterwards)
1. Stop the web server on the other machine (Ctrl-C).
2. Portainer > Stacks > `moe-n5105-test` > **Remove this stack** (removes the container).
3. Portainer > Volumes > `moe-n5105-packs` > **Remove** (deletes the 42 GB).
4. Portainer > Images > remove `moe-n5105-test`, any image named `<none>` that appeared, and `rust:1-slim-bookworm` / `debian:bookworm-slim` **only if they were not on your list from before**.
5. Build cache (the build leaves some behind, Portainer has no button for it): over SSH `docker builder prune -f` (this only costs a rebuild if you build other things).
6. Check: `docker ps -a | grep moe`, `docker volume ls | grep moe`, `docker images | grep -E "moe|rust|debian"` show nothing new, and the free space is back to what you wrote down.

# Step A: live demo smoke test on the Pi 5 + AI HAT+ (Hailo-8L)

Goal: before any custom training, show a pretrained YOLOv8 `.hef` from the Hailo Model Zoo detecting
objects on live camera input, running on the Hailo NPU.

## 0. Choose the OS first (this affects the whole benchmark)

| Raspberry Pi OS (64-bit) | HailoRT from `apt install hailo-all` | Runs HEFs compiled with DFC 3.33.1? |
|---|---|---|
| Bookworm | 4.20 | No. The HEF is newer than the runtime. |
| Trixie | 4.23 | Yes. 4.23 is the runtime generation released with DFC 3.33.x. |

Source: Hailo's HailoRT 4.23 release announcement and follow-up answers on the Hailo community forum
(late 2025). Package versions move, so confirm on your own Pi with `apt-cache policy hailort`.

The INT8 models in this project are compiled with Dataflow Compiler 3.33.1 (Hailo Model Zoo 2.18), so the Pi
needs HailoRT 4.23. The pretrained demo below works on either OS, but the benchmark steps need 4.23, so
**Trixie is the practical choice for the whole project**. If Bookworm is mandatory, HailoRT 4.23 has to be
installed manually from Hailo's Developer Zone packages, which is outside this guide. Record whichever you use.

## 1. Hardware

1. Fit the AI HAT+ (13 TOPS) on the Pi 5: GPIO stacking header, PCIe ribbon cable, standoffs.
2. Connect the Pi Camera to a CAM/DISP port (or plug in a USB camera).
3. Use the official 27 W USB-C supply and the active cooler. Under-voltage and heat both cause throttling.

## 2. OS and firmware

```bash
# Flash Raspberry Pi OS 64-bit (with desktop) using Raspberry Pi Imager, boot, then:
sudo apt update && sudo apt full-upgrade -y
sudo rpi-eeprom-update -a          # bootloader new enough for the HAT+
sudo reboot
```

Optional PCIe Gen 3 (default is Gen 2). Record which one you benchmark with:

```bash
sudo raspi-config                  # Advanced Options -> PCIe Speed -> enable Gen 3, then reboot
# equivalent: add  dtparam=pciex1_gen=3  to /boot/firmware/config.txt
```

## 3. Hailo software

```bash
sudo apt install -y dkms           # must be installed before hailo-all, or the PCIe driver is not built
sudo apt install -y hailo-all
sudo reboot
```

Verify:

```bash
hailortcli fw-control identify     # must print "Device Architecture: HAILO8L"
hailortcli --version               # record this (HailoRT version)
dmesg | grep -i hailo              # driver loaded, firmware loaded, no errors
sudo lspci -vv | grep -A40 -i hailo | grep LnkSta    # Speed 5GT/s = Gen 2, 8GT/s = Gen 3
rpicam-hello -t 5000               # camera works on its own
```

## 4a. Demo with rpicam-apps (Pi Camera, quickest)

```bash
sudo apt install -y rpicam-apps    # normally already present
ls /usr/share/rpi-camera-assets/ | grep hailo
rpicam-hello -t 0 --post-process-file /usr/share/rpi-camera-assets/hailo_yolov8_inference.json
```

A preview window opens with boxes and COCO labels. The JSON file names the `.hef` it loads
(a Hailo Model Zoo YOLOv8 compiled for Hailo-8L, under `/usr/share/hailo-models/`). Note that file name
in your log.

## 4b. Demo with Hailo's example pipelines (Pi Camera or USB camera)

```bash
git clone https://github.com/hailo-ai/hailo-rpi5-examples.git
cd hailo-rpi5-examples
./install.sh                       # creates a venv and downloads the pretrained HEFs
source setup_env.sh
python basic_pipelines/detection.py --input rpi          # Pi Camera
python basic_pipelines/detection.py --input usb          # USB camera (or --input /dev/video0)
```

Flags and the default model have changed between releases of that repository; check its README and
`python basic_pipelines/detection.py --help`, and pass `--hef-path <file>.hef` to force a YOLOv8 HEF
from the downloaded `resources/` folder.

## 5. Prove the NPU is doing the work

```bash
hailortcli benchmark /usr/share/hailo-models/<the yolov8 hef from step 4a>
hailortcli monitor                 # in a second terminal while the demo runs (export HAILO_MONITOR=1 first)
```

## 6. What to write down for the advisor

- Pi model and RAM, OS release (`cat /etc/os-release`), kernel (`uname -r`)
- `hailortcli --version` and the `fw-control identify` output
- PCIe link speed (Gen 2 or Gen 3)
- Camera model, the exact command used, the `.hef` file name
- A screenshot or short screen recording of the live boxes, and the FPS shown

# VISION AI: install and test in 15 minutes

## 1. Install (once)

**Windows 10/11**
1. Install **Python 3.12** from <https://www.python.org/downloads/windows/>. On the first screen tick
   **Add python.exe to PATH**.
2. Download this project (green **Code** button → **Download ZIP**, then unzip), or `git clone` it.
3. Double-click **`install.bat`**. It takes a few minutes and needs internet only this once.
4. At the end it asks for an **administrator password** (at least 10 characters). Remember it.

**Linux:** `./install.sh`

## 2. Start

Double-click **`start.bat`** (Linux: `./start.sh`). The dashboard opens at <http://127.0.0.1:8000>.
Sign in as `admin` with your password. Keep the black window open while the system runs.

## 3. Test it, in any order

| To test with | Do this |
|---|---|
| **A photo** | **Test** tab → **Choose a photo**. It shows the plates read, with boxes. Nothing is saved. |
| **A video** | **Test** tab → **Upload a video** → **Use as camera** → **Save camera**. It plays in a loop like a live camera and vehicles appear on **Live**. |
| **USB or laptop webcam** | **Settings → Cameras → Add camera** → Camera type **USB or built-in webcam** → **Test connection** → **Save camera**. |
| **Phone as a camera** | Install **IP Webcam** (Android) or **DroidCam** on the phone, join the same Wi-Fi as the PC, start the server in the app. Then **Add camera** → **Phone camera over Wi-Fi**, type the IP address the app shows → **Test connection** → **Save camera**. |
| **CCTV camera** | **Add camera** → **CCTV / IP camera (RTSP)**, paste the RTSP address from the camera's manual. |
| **Nothing yet** | **Add camera** → **Demo picture**. |

For a gate camera, choose the **Direction mode**: *Virtual line* for one camera that sees both
directions (open the camera again after saving and click two points on its picture to draw the
line), or *Entry lane* / *Exit lane* for a camera that only sees one direction.

## 4. Daily use

- **Live**: the last vehicle, big, with plate, IN/OUT and time. A yellow striped bar means plates
  are *not* being read (camera offline or AI not ready) and says why.
- **Review**: readings the system was not sure about. Confirm, correct or reject them.
- **History**: search by plate, date, direction; export CSV.
- **Settings → Users**: add guards (*security*: view only) and operators (can review).

## If something goes wrong

| Problem | Fix |
|---|---|
| `install.bat` says Python was not found | Install Python 3.12 with **Add python.exe to PATH** ticked, then run it again. |
| Phone camera test fails | Open `http://PHONE-IP:8080` in the PC's browser. If that fails too, the phone and PC are not on the same Wi-Fi (guest Wi-Fi often blocks this). |
| Webcam test fails | Close other apps using the camera (Zoom, Teams, Camera app), or try Camera 1. |
| Forgot the admin password | In the project folder: `.venv\Scripts\python.exe -m vision_ai user passwd admin` |
| Slow | **Settings → System health** shows the speed of each step. See `docs/vision-ai-setup.md`, section 7. |

Everything runs on this PC. No data leaves it. Full documentation: `docs/vision-ai-setup.md`,
`docs/vision-ai-cameras.md`.

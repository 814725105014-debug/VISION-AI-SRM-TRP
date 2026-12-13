# VISION AI: install and test in 10 minutes

## 1. Install (once)

**Windows 10/11:** double-click **`VISION-AI-Setup-<version>.exe`** and click **Next** until
**Finish**. It contains everything (Python, libraries, AI models): no internet, no administrator
rights, nothing else to install. Windows may show *"Windows protected your PC"* because the setup
file is not signed: click **More info → Run anyway**.

**Already installed? Update instead.** Close VISION AI, double-click **`VISION-AI-Update-<version>.exe`**
and click **Update**. It replaces only the program files inside the existing installation; your
database, photos, cameras, users and settings in `%LOCALAPPDATA%\VISION AI\data` stay as they are. It
refuses to run if VISION AI is not installed.

To build the setup file yourself (on Linux): `installer/build_windows.sh` → `dist/`; the update file:
`installer/build_update.sh` → `dist/`.

*Without the setup file* (developers): `install.bat` then `start.bat` on Windows, or `./install.sh`
then `./start.sh` on Linux.

## 2. Start

Open **VISION AI** from the desktop or the Start menu. The dashboard opens in your browser at
<http://127.0.0.1:8000> and a VISION AI icon appears next to the clock (right-click: *Open
dashboard*, *Stop VISION AI*).

The first time, the dashboard asks you to **create the administrator account**. After that, sign in
with it.

## 3. Test it, in any order

| To test with | Do this |
|---|---|
| **A photo** | **Test** tab → **Choose a photo**. It shows the plates read, with boxes. Nothing is saved. |
| **A video** | **Test** tab → **Upload a video** → **Use as camera** → **Save camera**. It plays in a loop like a live camera. Its vehicles are **test results**: they appear under **Test → Test results**, never in the real log, counts or reports, and are deleted when you remove that camera (you are also asked whether to delete the video file), with **Clear test results**, or after 24 hours. |
| **USB or laptop webcam** | **Settings → Cameras → Add camera** → Camera type **USB or built-in webcam** → **Test connection** → **Save camera**. |
| **Phone as a camera** | Install **IP Webcam** (Android) or **DroidCam** on the phone, join the same Wi-Fi as the PC, start the server in the app. Then **Add camera** → **Phone camera over Wi-Fi**, type the IP address the app shows → **Test connection** → **Save camera**. |
| **CCTV camera** | **Add camera** → **CCTV / IP camera (RTSP)**, paste the RTSP address from the camera's manual. |
| **Nothing yet** | **Add camera** → **Demo picture**. |

Give every camera its **Gate** (for example *Main gate*, *Hostel gate*) and a name (*Entry 1*,
*Exit 1*). The Dashboard counts each gate separately and the **Cameras** page groups them by gate.

For a gate camera, choose its **Role at the gate**: *Entry camera* (every vehicle it sees is IN),
*Exit camera* (every vehicle is OUT), or *Both ways* for one camera that sees both directions (open
the camera again after saving and click two points on its picture to draw the line).

## 4. Daily use

- **Live**: the last vehicle, big, with plate, IN/OUT and time. A yellow striped bar means plates
  are *not* being read (camera offline or AI not ready) and says why.
- **Review**: readings the system was not sure about. Confirm, correct or reject them.
- **History**: search by plate, date, direction; export CSV.
- **Vehicles**: the campus list of staff, student and college-bus plates, and **blocked** plates.
  Add them one by one or **Import CSV** (a spreadsheet saved as CSV with the columns
  `plate, owner, category, note`). A blocked plate at the gate turns the top of the screen red and beeps.
- **Settings → Users**: add guards (*security*: view only) and operators (can review).

## If something goes wrong

| Problem | Fix |
|---|---|
| Phone camera test fails | Open `http://PHONE-IP:8080` in the PC's browser. If that fails too, the phone and PC are not on the same Wi-Fi (guest Wi-Fi often blocks this). |
| Webcam test fails | Close other apps using the camera (Zoom, Teams, Camera app), or try Camera 1. |
| Forgot the admin password | Open a Command Prompt and run: `"%LOCALAPPDATA%\Programs\VISION AI\python\python.exe" -m vision_ai --data-dir "%LOCALAPPDATA%\VISION AI\data" user passwd admin` |
| VISION AI does not start | The reason is in `%LOCALAPPDATA%\VISION AI\data\vision_ai.log`. |
| Where is my data? | `%LOCALAPPDATA%\VISION AI\data` (database and photos). Uninstalling asks before deleting it. |
| Slow | **Settings → System health** shows the speed of each step. See `docs/vision-ai-setup.md`, section 7. |

Everything runs on this PC. No data leaves it. Full documentation: `docs/vision-ai-setup.md`,
`docs/vision-ai-cameras.md`.

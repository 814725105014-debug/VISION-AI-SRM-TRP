# VISION AI: connecting cameras

## Which camera addresses are allowed

To stop the dashboard being used to reach arbitrary machines, a camera address must be one of:

| Kind | Example |
|---|---|
| Android phone (IP Webcam) | `192.168.1.7:8080` |
| Android phone (DroidCam) | `192.168.1.7:4747` |
| CCTV / IP camera (RTSP) | `rtsp://admin:{env:GATE_CAM_PASSWORD}@192.168.1.20:554/stream1` |
| USB / built-in webcam | `0` (then `1`, `2` … up to `9`) |
| Recorded video for testing | `gate.mp4` (the file must be inside `data/videos/`) |
| No camera | `demo` |

Network cameras must be on a **private address** (`10.x`, `172.16–31.x`, `192.168.x`, link-local or
this PC). A camera with a hostname (for example `gatecam.college.local`) must first be added by an
admin to *Settings → Storage and security → Allowed camera hostnames*. Public internet addresses are
always refused.

**Passwords.** The address is stored only in the local database and is never shown again: the
dashboard, logs and API show `rtsp://192.168.1.20:554/stream1` with the user name and password removed.
Better still, keep the password out of the database: write `{env:GATE_CAM_PASSWORD}` in the address
and set that environment variable before starting (`$env:GATE_CAM_PASSWORD = "..."` in PowerShell).

## Android phone with IP Webcam (step by step)

1. Install **IP Webcam** (by Pavel Khlebovich) from the Play Store.
2. Connect the phone to the **same Wi-Fi** as the gate PC. Turn off mobile data so it cannot switch networks.
3. In the app: *Video preferences → Video resolution* `1280x720` (higher costs CPU and Wi-Fi; lower loses
   small plates). *Quality* about 70. Optionally *Focus mode → Continuous video*.
4. Plug the phone into a charger; in *Power management* enable *Prevent sleep* / keep the screen dimmed.
5. Scroll down and tap **Start server**. The phone shows an address such as `http://192.168.1.7:8080`.
6. On the gate PC, open the dashboard → *Settings → Cameras → Add camera*.
   - ID `gate`, Name `Main gate`.
   - Camera address: `192.168.1.7:8080` (the *Android IP Webcam* button fills in the pattern).
   - Click **Test connection**. You should see the resolution and frame rate within 10 seconds.
7. Choose the direction mode (below), draw the line if needed, and **Save camera**.
8. Ask the network admin to give the phone a **fixed IP** (DHCP reservation), otherwise the address can
   change after a reboot.

If the test fails: open `http://192.168.1.7:8080` in the gate PC's browser. If that also fails, the PC
and phone are not on the same network (guest Wi-Fi often isolates devices) or a firewall blocks it.

DroidCam works the same way with port `4747`.

## CCTV / IP camera (RTSP)

Find the RTSP address in the camera's manual or web page. Common patterns:

| Brand | Address |
|---|---|
| Hikvision | `rtsp://user:pass@IP:554/Streaming/Channels/101` (main stream), `.../102` (sub stream) |
| Dahua / CP Plus | `rtsp://user:pass@IP:554/cam/realmonitor?channel=1&subtype=0` |
| Generic ONVIF | see the camera's ONVIF *media profile* |

Use the stream that is around 1280×720 at 10–15 fps; a 4K main stream wastes CPU. VISION AI connects
over TCP, gives up after 5 seconds on an unreachable camera and keeps retrying with back-off, so a dead
camera never blocks the others.

## Direction modes

| Mode | Use when | Result |
|---|---|---|
| **Entry lane** (`in`) | The camera only sees the entry lane | Every vehicle is IN |
| **Exit lane** (`out`) | The camera only sees the exit lane | Every vehicle is OUT |
| **Virtual line** (`line`) | One camera sees both directions, or the view includes public-road traffic | When a polygon is saved, record only stable tracked vehicles that stay inside it for 3 frames and cross the finite gate line; IN or OUT comes from crossing direction |

### Drawing the gate polygon and virtual line

In *Settings → Cameras*, edit the camera and select the **Both ways / virtual line** mode. On its
snapshot, click **Draw gate region**, then click at least three points around the campus approach
lane. Click **Finish region** when you are done. The green outline is the polygon. To start over,
click **Reset region**; an empty polygon keeps the old camera behavior. Click **Save camera** to keep
the polygon across restarts.

With region drawing finished, click two points across the gate line. The yellow arrow points to the
**IN side**. A vehicle that crosses toward the arrow is IN; crossing the other way is OUT. Use
*Entering vehicles end up on the* to flip it.

- Draw the polygon around the lane vehicles actually use. Keep the public road and side parking
  outside the polygon. It is a filter for event decisions only: the full camera frame is still used
  for vehicle detection and plate reading.
- Set line endpoints across the entrance. The virtual line is a finite segment, so crossing its
  extension beyond either endpoint is ignored.
- With a polygon, the tracked road-contact point must stay inside it for three observed frames, and
  the track must cross the line. A stationary vehicle, or one that turns back before crossing,
  creates no event. Once a real crossing is confirmed, an unreadable plate still creates a review
  event.
- Without a polygon, existing camera settings keep their old behavior. The 2% line margin prevents
  small tracking jitter from counting as a crossing. A track that crosses and returns is marked
  UNKNOWN for review.
- Check real passages in *History*; if IN and OUT are swapped, flip the side.

## Placing the camera

- Height about 1.5–3 m, looking along the lane, angle to the plate under about 30°.
- Plates should be at least 80–100 px wide in the image (the minimum the system reads is 60 px; narrower plates were mostly misread in validation).
- Avoid pointing into headlights or the low sun; add a light for night use (IR cameras without visible
  light can make retro-reflective plates glare).
- One vehicle at a time in view gives the best results; a speed breaker helps.

## Several cameras

Add one camera per lane (for example `gate-in` in *Entry lane* mode and `gate-out` in *Exit lane*
mode). Each camera has its own capture and processing thread; on a weak PC each extra camera
reduces the frame rate of all of them.

## Testing with recorded video

Copy clips into `data/videos/` and add them as cameras (`gate.mp4`), or process them offline:

```powershell
python -m vision_ai replay data\videos\gate.mp4 --mode line --line 0.05,0.6,0.95,0.6 --in-side left --data-dir data\replay-test
```

The replay writes events and evidence to the given data folder exactly as live operation would.

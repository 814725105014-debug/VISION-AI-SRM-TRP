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
| **Virtual line** (`line`) | One camera sees both directions | IN or OUT from which way the vehicle crossed the line; UNKNOWN if it turned back or the path was unclear |

### Drawing the virtual line

In the camera editor, click two points on the snapshot. The arrow points to the **IN side**: a vehicle
that starts on the other side and ends on the arrow's side is IN. Use *Entering vehicles end up on the*
to flip it. Tips:

- Put the line across the lane where every vehicle passes fully, not at the frame edge.
- A vehicle must clearly cross (by the *margin*, default 2 % of the image) to count, so jitter on the
  line does not create crossings. A vehicle that crosses and comes back is logged as UNKNOWN with the
  reason, never silently dropped (if *Line mode: also log vehicles that did not cross* is on, vehicles
  that never crossed are logged as UNKNOWN too).
- Check the first few real passages in *History*; if IN and OUT are swapped, flip the side.

## Placing the camera

- Height about 1.5–3 m, looking along the lane, angle to the plate under about 30°.
- Plates should be at least 80–100 px wide in the image (the minimum the system reads is 50 px, and
  smaller crops are enlarged first; narrower plates were mostly misread in validation).
- Avoid pointing into headlights or the low sun; add a light for night use (IR cameras without visible
  light can make retro-reflective plates glare).
- One vehicle at a time in view gives the best results; a speed breaker helps.

### Fast vehicles (bikes, autos, cars at speed)

A vehicle at 30 km/h crosses a 5 m gate view in about 0.6 s, and at 50 km/h in 0.35 s. No software can
invent the frames that never existed, so the camera has to supply them:

| What | Setting | Why |
|---|---|---|
| Frame rate | **30 fps or more** (25 fps minimum) | At 30 fps a 0.5 s passage is 15 frames; at 15 fps it is 7. The system now uses every frame it is given. |
| Shutter / exposure | **1/500 s or faster**, or lower the exposure until the picture is a little dark | The usual cause of "the plate is never read" is motion blur, not resolution. On a phone app look for *exposure* / *shutter*; on a CCTV camera set *exposure time* to 1/500, *gain* up as needed. Slow shutter + 30 fps is not possible: the camera will drop to a slower rate. |
| Resolution | 1280×720 at the plate area; 1080p if the PC allows | The plate needs ~80–100 px width. A 4K stream costs CPU without helping if the plate is still small. |
| Angle | Along the lane, plate height, under 30° | A plate seen at 60° from the side is half as wide in pixels and much harder to read. |
| Light | Even light on the plate, no headlight glare into the camera | Motion blur and glare together are what make night reads fail. |
| Speed | **A speed breaker or a 10–15 km/h limit at the barrier** | This is the cheapest improvement available: halving the speed doubles the number of usable frames and removes most of the blur. |

The dashboard shows what the gate PC is doing with those frames, per camera: *Camera FPS* (frames
arriving), *AI FPS* (frames processed), and **Frames dropped** with a percentage. Frames are dropped
only when the PC cannot keep up; the log repeats the same numbers every 30 s
(`Frames dropped | Log dropped frames every (s)`). A high drop percentage means: lower the stream
resolution, use one camera per PC, or turn off the zoomed second pass (`Small vehicles: zoomed second
pass`) for that camera.

If the camera sees a lot of road that is not the gate (a pavement, a swaying tree), set the **gate
zone** in *Settings → Detection* (`vehicle_roi`, for example `0.15,0.35,0.85,0.95`). Motion outside it
then no longer wakes the detectors, and the vehicle detector looks at the zone only, which puts more
pixels on the vehicles that matter.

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

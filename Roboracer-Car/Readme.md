# RoboRacer car: start the JetRacer app

On the real car you use the same app as in the simulator: the same tabs (**Drive**, **Collect**, **Train**,
**Self‑Drive**, **Obstacles**), the same buttons and the same keys. The app runs on the car's Jetson. You open
it in the browser on your laptop, connected to the car with the USB‑C cable or over Wi‑Fi: the steps are the
same either way.

## Your car

| | |
|---|---|
| Car | `rc5` |
| Account | `rc5` |
| Password | `ENTER-PASSWORD-HERE` |
| Car name (cable or Wi‑Fi) | `rc5.local` |
| If the name doesn't work: address over the USB‑C cable | `192.168.55.1` |
| If the name doesn't work: address over Wi‑Fi `UNICS_5G` | `192.168.0.231` |
| App in your browser | http://localhost:8765 |

You need a terminal on your laptop: **PowerShell** on Windows, **Terminal** on macOS or Linux.

## Safety

- The first time you drive, put the car **on the stand with the wheels off the ground**.
- Keep a hand near the **ESC switch**. Switching it off always stops the motor.
- In the app, **Esc** or the red **Stop** button stops the car at any time.
- The car also stops by itself if your laptop loses the connection (closed tab, Wi‑Fi drop, closed terminal).

## 1. Turn the car on

1. Turn on the Jetson and wait about a minute for it to start.
2. Leave the **ESC switched off** for now.

## 2. Connect your laptop

Connect your laptop to the car in one of two ways:

- **USB‑C cable** from your laptop to the Jetson, or
- **Wi‑Fi**: join the network **`UNICS_5G`**.

Collecting and training work either way. To let the car drive on the track, use **Wi‑Fi**: unplugging the
cable ends the connection, and that stops the app and the car.

Then type this in the terminal (the same command for the cable and for Wi‑Fi):

```
ssh -L 8765:localhost:8765 rc5@rc5.local
```

If it says `Could not resolve hostname rc5.local`, use the car's address instead of `rc5.local`:
`192.168.55.1` over the cable, `192.168.0.231` over Wi‑Fi.

- The first time, it asks `Are you sure you want to continue connecting?`. Type `yes`.
- Type the password and press Enter. Nothing shows while you type: that is normal.
- You are in when the prompt shows `rc5@rc5:~$`.

## 3. Start the app

In the same terminal:

```
jetracer-car
```

Wait for `JetRacer app running at http://localhost:8765` (about 20 seconds). Keep this terminal open while you
work: closing it stops the app and the car.

Now switch the **ESC on**.

## 4. Open it in your browser

Go to **http://localhost:8765** on your laptop. Check that the car's name in the top bar is **rc5**.

Then work through the tabs as in the simulator. Press `?` in the app for the keyboard shortcuts.

Teammates can watch from their own laptops: each connects with the command from step 2 and opens the same
address. Only one person runs `jetracer-car`.

## 5. Finish

1. Press **Esc**, then switch the **ESC off**.
2. In the terminal, press **Ctrl+C** to stop the app.
3. Shut the Jetson down before you unplug its power:

   ```
   sudo shutdown -h now
   ```

Your images and models stay on the car, in `~/jetracer/notebooks`. To copy them to your laptop, run this on the
laptop (not in the SSH session):

```
scp -r rc5@rc5.local:jetracer/notebooks .
```

## If something goes wrong

| You see | What to do |
|---|---|
| `Could not resolve hostname rc5.local` | Use the address instead: `192.168.55.1` over the cable, `192.168.0.231` over Wi‑Fi. |
| `Connection timed out` or `No route to host` | Is the cable plugged in, or your laptop on `UNICS_5G`? Is the car on? Wait a minute after turning it on. |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | Over the cable every car is `192.168.55.1`, so this happens after using another car. Run `ssh-keygen -R 192.168.55.1`, then connect again. |
| `Permission denied` | Wrong password or account. |
| The browser can't reach the page, and the terminal shows `connect failed: Connection refused` | The app isn't running yet. Run `jetracer-car` and wait for "running". |
| `The JetRacer app is already running` | A teammate (or an old session) already started it. Just open the page. |
| `Address already in use` when you connect | Another terminal on your laptop is already connected with `-L 8765`. Close it, then connect again. |
| The car card shows a red dot at the camera | The camera cable is loose. Tell your instructor. |
| The car card shows `servo driver not found` | A loose wire between the Jetson and the servo board. Tell your instructor. |
| The wheels don't turn | Is the ESC on and the battery charged? Try a higher Top speed or Speed. |
| `Lost contact with the car` | The connection dropped (Wi‑Fi, or the cable was unplugged) or the app stopped. Connect again and run `jetracer-car`. |

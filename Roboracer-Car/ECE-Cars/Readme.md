# RoboRacer ECE cars (ece381-…): start the JetRacer app

On the real car you use the same app as in the simulator: the same tabs (**Drive**, **Collect**, **Train**,
**Self‑Drive**, **Obstacles**), the same buttons and the same keys. The app runs on the car's Jetson. You open
it in the browser on your laptop, connected to the car with the USB‑C cable or over Wi‑Fi: the steps are the
same either way.

This page is for the cars whose account starts with **`ece381-`**. For the `rc…` cars, see
[RC-Cars](../RC-Cars/Readme.md).

## Your car

Your instructor tells you **which car** and its **password**.

| Car | Account | Car name |
|---|---|---|
| ece381-16 | `ece381-16` | `ece381-16.local` |
| ece381-41 | `ece381-41` | `ece381-41.local` |
| ece381-50 | `ece381-50` | `ece381-50.local` |

Over the USB‑C cable every car's address is `192.168.55.1`. The app opens at **http://localhost:8765** in your
browser, whichever way you connect.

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

Connect your laptop to the car in one of two ways. Everything after this step is the same for both.

- **USB‑C cable** from your laptop to the Jetson, or
- **Wi‑Fi**: the car and your laptop on the **same Wi‑Fi network**. The first time on a network, put the car on
  it ([below](#put-the-car-on-your-wi-fi)).

Collecting and training work either way. To let the car drive on the track, use **Wi‑Fi**: unplugging the
cable ends the connection, and that stops the app and the car.

Then type this in the terminal, with your car's account and name from the table (the same command for the
cable and for Wi‑Fi):

```
ssh -L 8765:localhost:8765 ACCOUNT@CAR-NAME
```

For example, on ece381-50:

```
ssh -L 8765:localhost:8765 ece381-50@ece381-50.local
```

If it says `Could not resolve hostname`, use the car's address instead of the name: `192.168.55.1` over the
cable, or the Wi‑Fi address from `hostname -I` ([below](#put-the-car-on-your-wi-fi)).

- The first time, it asks `Are you sure you want to continue connecting?`. Type `yes`.
- Type the password and press Enter. Nothing shows while you type: that is normal.
- You are in when the prompt shows your car, e.g. `ece381-50@ece381-50:~$`.

### Put the car on your Wi-Fi

Once per Wi‑Fi network; the car remembers it.

1. Connect with the **USB‑C cable** and log in (the command above, with `ece381-50.local` or `192.168.55.1`).
2. Put the car on the network (with its name and password; keep the quotes):

   ```
   sudo nmcli device wifi connect "NETWORK-NAME" password "WIFI-PASSWORD"
   ```

   `sudo` asks for the car's password first.
3. Check it and note the car's Wi‑Fi address, the **first** address shown:

   ```
   hostname -I
   ```

4. Type `exit`, unplug the cable, connect your laptop to the same Wi‑Fi, and log in again with the car's name
   (or that address).

Some networks don't let laptops reach other devices (campus networks such as eduroam or NJITsecure often
don't). Then `ssh` times out over Wi‑Fi: use another network, e.g. a phone hotspot or the lab's own router.

## 3. Start the app

In the same terminal:

```
jetracer-car
```

Wait for `JetRacer app running at http://localhost:8765` (about 20 seconds). Keep this terminal open while you
work: closing it stops the app and the car.

Now switch the **ESC on**. Always in this order: the app first, then the ESC. An ESC that is switched on before
the app is running may hum and not drive.

## 4. Open it in your browser

Go to **http://localhost:8765** on your laptop. Check that the car's name in the top bar is your car.

Then work through the tabs as in the simulator. Press `?` in the app for the keyboard shortcuts.

Teammates can watch from their own laptops over Wi‑Fi: each connects with the command from step 2 and opens
the same address. Only one person runs `jetracer-car`.

## 5. Finish

1. Press **Esc**, then switch the **ESC off**.
2. In the terminal, press **Ctrl+C** to stop the app.
3. Shut the Jetson down before you unplug its power:

   ```
   sudo shutdown -h now
   ```

Your images and models stay on the car, in `~/jetracer/notebooks`. To copy them to your laptop, run this on the
laptop (not in the SSH session), e.g. for ece381-50:

```
scp -r ece381-50@ece381-50.local:jetracer/notebooks .
```

## If something goes wrong

| You see | What to do |
|---|---|
| `Could not resolve hostname` | Use the address instead of the name: `192.168.55.1` over the cable, or the car's Wi‑Fi address (`hostname -I`, [above](#put-the-car-on-your-wi-fi)). |
| `Connection timed out` or `No route to host` | Is the cable plugged in, or are the car and your laptop on the same Wi‑Fi? Is the car on? Wait a minute after turning it on. Over Wi‑Fi: the network may block devices from reaching each other ([above](#put-the-car-on-your-wi-fi)). |
| `REMOTE HOST IDENTIFICATION HAS CHANGED` | Over the cable every car is `192.168.55.1`, so this happens after using another car. Run `ssh-keygen -R 192.168.55.1`, then connect again. |
| `Permission denied` | Wrong password or account. |
| The browser can't reach the page, and the terminal shows `connect failed: Connection refused` | The app isn't running yet. Run `jetracer-car` and wait for "running". |
| `The JetRacer app is already running` | A teammate (or an old session) already started it. Just open the page. |
| `Address already in use` when you connect | Another terminal on your laptop is already connected with `-L 8765`. Close it, then connect again. |
| The car card shows a red dot at the camera | The camera's ribbon cable is loose. Tell your instructor. |
| The car card shows `servo driver not found` | A loose wire between the Jetson and the servo board. Tell your instructor. |
| The motor hums, or the wheels don't turn | Switch the ESC off, check that the app is running, then switch the ESC on again. Is the battery charged? Try a higher Top speed or Speed. |
| `Lost contact with the car` | The connection dropped (Wi‑Fi, or the cable was unplugged) or the app stopped. Connect again and run `jetracer-car`. |

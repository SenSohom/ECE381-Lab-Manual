# RoboRacer car ece381-50: collect, train and drive

You train a neural network to drive this car around the track. It is the same job as in the simulator:

1. **Test** the car: steering and motor.
2. **Collect** camera images and click where the car should drive.
3. **Train** a ResNet-18 on your images.
4. **Drive**: the car steers itself with your model, and you time the laps.

You work on the Jetson itself, with a monitor, keyboard and mouse. To drive on the track you unplug them and
use a laptop over Wi-Fi (step 6).

## This car

| | |
|---|---|
| Jetson account | `ece381-50` |
| Account password | `ENTER-PASSWORD-HERE` |
| Jupyter password | `jetson` |
| Wi-Fi network | `UNICS_5G` |
| Jetson Wi-Fi address | `192.168.0.211` |
| Jupyter on the Jetson | http://localhost:8888 |
| Jupyter from a laptop on `UNICS_5G` | http://192.168.0.211:8888 |
| Your files | `~/jetracer/notebooks` |

## Safety

- The first time you run anything that moves the car, put it **on a stand with the wheels off the ground**.
- Keep a hand near the **ESC power switch**. Switching it off always stops the motor.
- To stop the code, press the **■** (Interrupt the kernel) button in Jupyter's toolbar. The drive code puts
  the car back to neutral when it stops.
- If the wheels spin by themselves as soon as a notebook starts, switch the ESC off and tell your instructor.

## 1. Connect the Jetson and log in

1. Plug the monitor into the Jetson's **DisplayPort** socket (use a DisplayPort-to-HDMI adapter for an HDMI
   monitor), and plug in a USB keyboard and mouse.
2. Turn on the Jetson. Leave the **ESC switched off** for now.
3. At the login screen choose **ece381-50** and type the account password from the table.
4. Open a terminal: **Ctrl + Alt + T**.

Check that you are on the right car:

```bash
hostname          # ece381-50
hostname -I       # the first address is the Wi-Fi address, normally 192.168.0.211
```

## 2. Start the code (Jupyter Lab)

Jupyter Lab starts by itself when the Jetson boots. Check that it is running and open it:

```bash
systemctl is-active jetracer-jupyter      # should print: active
firefox http://localhost:8888 &
```

Log in with the Jupyter password `jetson`. In the file list on the left, open **jetracer → notebooks**.

If it does not print `active`, restart it (sudo asks for the account password), wait 10 seconds and open the
page again:

```bash
sudo systemctl restart jetracer-jupyter
```

The notebooks you use:

| Notebook | What it is for |
|---|---|
| `basic_motion.ipynb` | Step 3: test steering and motor |
| `interactive_regression.ipynb` | Steps 4 and 5: collect images and train |
| `road_following.ipynb` | Step 6: drive with your model |

How to work with a notebook:

- Click a cell, then press **Shift + Enter** to run it and move to the next one. Run the cells **in order,
  from the top**.
- **Only one notebook can use the camera and the car at a time.** Before you open the next notebook, shut the
  previous one down: **Kernel → Shut Down Kernel**.

## 3. Test the car (`basic_motion.ipynb`)

Put the car **on the stand**, then switch the **ESC on**.

1. Run the first cell (`car = NvidiaRacecar()`). The steering centres.
2. Test the steering. Change the number in the `car.steering = ...` cell and run it again each time:

   | Value | The front wheels should |
   |---|---|
   | `car.steering = -0.5` | turn **left** |
   | `car.steering = 0.5` | turn **right** |
   | `car.steering = 0` | point straight ahead |

3. Test the motor with the `car.throttle = ...` cell:

   | Value | The rear wheels should |
   |---|---|
   | `car.throttle = 0.3` | spin **forward** |
   | `car.throttle = 0` | stop |

   Always finish with `car.throttle = 0`. Skip the `car.throttle_gain = 0.5` cell.

If the steering goes the wrong way or the wheels spin backwards, stop here and tell your instructor.

When everything works: **Kernel → Shut Down Kernel**.

## 4. Collect images (`interactive_regression.ipynb`)

You don't need the motor for this step: switch the **ESC off** and move the car around the track by hand.

**Optional: start with an empty dataset.** The car already has a test dataset and model from your instructor.
To start from zero, move them into a backup folder first (before you open the notebook):

```bash
cd ~/jetracer/notebooks
mkdir -p backup && mv road_following_A road_following_B road_following_model.pth backup/
```

Open `interactive_regression.ipynb` and run the cells in order, down to and including the last one
(**All together!**). It shows the live camera image, the last saved image, the dataset and the image count.

How to label:

1. Put the car on the track.
2. Look at the live camera image (top left) and **click the spot on the track the car should drive
   towards**. Normally that is the middle of the lane, a little way ahead.
3. Each click saves one image into the selected dataset. A green circle on the right shows where you clicked,
   and **count** goes up.
4. Move the car a little and repeat.

Good images to collect:

- **The whole track**, especially the corners. Gaps are places your model has never seen.
- **Recovery images.** Put the car near the edge, or pointing at the wall, and click back on the path.
  Without them the car can't recover once it drifts.
- Different lighting and positions in the lane.
- A few hundred images is a good start.

**Dataset A and B.** The **dataset** menu switches between two folders. For example, keep your normal laps
in A and extra corner or recovery images in B. Training uses dataset A unless you change `TRAIN_ON` (step 5).

Your images are saved here, one file per click (the name starts with the x and y you clicked):

```bash
ls ~/jetracer/notebooks/road_following_A/apex | wc -l     # number of images in dataset A
```

## 5. Train the model (same notebook)

The training panel is under the camera in the **All together!** view.

1. Set **epochs** (10 by default).
2. Click **train**. The progress bar and **loss** update as it trains. The loss should go down.
3. When it finishes, the model is **saved automatically** to `road_following_model.pth`, and a line shows the
   time and how many images it used.
4. The live view switches on: a **blue circle** shows where the model wants to steer. Move the car around the
   track by hand and check that the circle follows the path, including in the corners.

If the circle is wrong somewhere, collect more images at that spot and click **train** again.

**Settings you can change.** These are in the training cell, the one with `BATCH_SIZE`:

| Setting | Default | Try |
|---|---|---|
| epochs (in the panel) | 10 | 20–50 |
| `TRAIN_ON` | `['A']` | `['A', 'B']` to train on both datasets |
| `BATCH_SIZE` | 8 | 16 or 32 |
| Optimizer | `torch.optim.Adam(model.parameters())` | Adam with a learning rate, e.g. `torch.optim.Adam(model.parameters(), lr=1e-4)`, or the SGD line under it |

Augmentation settings (`ColorJitter`) are in the **Task** cell. The network is chosen in the **Model** cell
(ResNet-18 by default).

After you change a setting, re-run that cell and every cell after it.

- Clicking **train** again **continues** training the same model.
- To start again from a fresh network, re-run the **Model** cell, then the cells after it.
- Training overwrites `road_following_model.pth`. To keep a model you like, copy it first:

```bash
cp ~/jetracer/notebooks/road_following_model.pth ~/jetracer/notebooks/model_run1.pth
```

If you change the network (for example to ResNet-34), also change `resnet18` to the same network in the two
model cells of `road_following.ipynb`.

When you are done: **Kernel → Shut Down Kernel**.

## 6. Drive on the track (`road_following.ipynb`)

The car can't drive with the monitor cable attached, so run this notebook **from a laptop over Wi-Fi**:

1. On the Jetson, shut down the kernel of the training notebook (**Kernel → Shut Down Kernel**).
2. Connect a laptop to the Wi-Fi network `UNICS_5G` and open **http://192.168.0.211:8888** (password
   `jetson`). It is the same Jupyter with the same files.
3. Unplug the monitor, keyboard and mouse from the Jetson.
4. Put the car on the track and switch the **ESC on**.
5. Open `road_following.ipynb` on the laptop and run the cells in order. The **last cell starts driving
   straight away**, so run it only when the car is on the track and the track is clear.
6. To stop, press **■** in the toolbar. The car also stops by itself:
   - after 5 minutes;
   - if it is still stuck after 6 back-ups;
   - if the camera stops.

   The reason is printed under the cell.

While it drives, the live view shows the camera with a green circle where the model steers. Under it you see
the steering, the throttle and the seconds since the start.

If the car gets stuck against a wall, it backs up, turns towards the path and carries on.

**Tuning.** The settings are at the top of the driving cell. Change one, then run the cell again: you don't
need to re-run the cells above it.

| Setting | Default | What it does |
|---|---|---|
| `THROTTLE` | 0.25 | Speed. Start low and go up in steps of 0.02–0.05 |
| `STEERING_GAIN` | 1.0 | Higher = sharper turns |
| `STEERING_BIAS` | 0.00 | Shifts the steering left (−) or right (+) |
| `SMOOTHING` | 0.6 | Higher = smoother but slower steering response (0–0.9) |
| `DEADZONE` | 0.05 | Ignores tiny corrections on straights |
| `RUN_SECONDS` | 300 | Stops the car after this many seconds |

- The car wobbles left and right: lower `STEERING_GAIN`, or raise `SMOOTHING`.
- The car misses turns: raise `STEERING_GAIN`.
- The car pulls to the right: make `STEERING_BIAS` more negative, in steps of 0.05. If it pulls to the left,
  make it more positive.

If `hostname -I` showed a different Wi-Fi address in step 1, use that address instead of `192.168.0.211`.

## 7. Test and record your lap times

Time each lap with a stopwatch (or your phone) from the start line back to the start line. Keep one row per
run, so you can tell which change made the car faster:

| Run | Images (A / B) | Epochs | Other training changes | `THROTTLE` | `STEERING_GAIN` | Laps without help | Best lap (s) | Back-ups | Notes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | | | | | | | | | |
| 2 | | | | | | | | | |

A lap only counts if nobody touches the car. A back-up the car does by itself is allowed.

To make it faster: first make it reliable at a low `THROTTLE`, then raise the speed in small steps. Add
images where it goes wrong, and retrain.

## 8. Finish

1. Stop the driving cell (**■**) and switch the **ESC off**.
2. Copy your model and images to a USB stick if you want to keep them. Its folder is under
   `/media/ece381-50/`:

   ```bash
   cp -r ~/jetracer/notebooks/road_following_A ~/jetracer/notebooks/road_following_model.pth /media/ece381-50/YOUR-USB/
   ```

3. Shut the Jetson down before you unplug its power:

   ```bash
   sudo shutdown -h now
   ```

## If something goes wrong

| You see | What to do |
|---|---|
| The page at http://localhost:8888 does not open | `sudo systemctl restart jetracer-jupyter`, wait 10 seconds, reload. |
| The laptop can't open http://192.168.0.211:8888 | The laptop must be on `UNICS_5G`. On the Jetson, check the address with `hostname -I`. |
| The camera cell hangs or shows a camera error | Another notebook still has the camera: **Kernel → Shut Down All Kernels**, then run the notebook again from the top. If it still fails: `sudo systemctl restart nvargus-daemon`. |
| The wheels don't turn | Is the ESC on and the battery charged? Try a slightly higher `THROTTLE`. |
| The wheels spin as soon as the notebook starts | Switch the ESC off and tell your instructor. |
| `STOPPED: servo driver not responding (I2C)` | A loose wire between the Jetson and the servo driver. Tell your instructor. |
| `STOPPED: still stuck after 6 back-ups` | Put the car back on the track. Collect more images of that spot and retrain. |
| The blue circle is wrong in one corner | Collect more images in that corner, including recovery images, and train again. |
| `Error(s) in loading state_dict` in `road_following.ipynb` | The network in the model cells doesn't match the one you trained. Use the same one in both notebooks. |

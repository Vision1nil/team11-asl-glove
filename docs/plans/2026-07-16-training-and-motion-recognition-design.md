# ASL Glove Training and Motion-Recognition Design

## Purpose

This document explains how the glove's data collection, model training, live
recognition, and future motion sensing fit together. It also separates the
Friday prototype from later IMU phases so future ideas do not accidentally
expand the immediate scope.

The Friday prototype remains a real end-to-end system:

```text
five flex sensors
      |
      v
ESP32 ADC sampling
  - continuously samples and timestamps sensors
  - streams raw readings over USB serial
      |
      | USB serial
      v
Raspberry Pi 4 Model B (R4)
      |
      +--> selects and saves recording windows
      +--> derives versioned model features
      +--> model training
      |
      +--> live inference --> FastAPI/WebSocket --> dashboard
```

The Friday goal is recognition of a small set of distinct, static handshapes.
It is not yet continuous ASL translation.

## Device responsibilities and control flow

"Data collection" has two separate meanings in this system:

- **Sensor acquisition** happens on the ESP32 using Arduino-framework
  firmware. The ESP32 physically reads the flex sensors and, in a later phase,
  the MPU6050.
- **Recording management** happens on the R4. The dashboard determines which
  portion of the continuous stream becomes a labeled training recording, and
  the R4 permanently saves it.

The ESP32 continuously streams readings at the configured rate. It does not
need to stop and start whenever the dashboard records a gesture. When the user
clicks **Start recording**, the 500 ms countdown and three-second selection
window are controlled by the R4. This preserves the simplest and most reliable
USB protocol while keeping the sensor stream available for live status and
inference.

### ESP32 responsibilities

- Sample the five flex-sensor ADC channels.
- Later, read all six MPU6050 axes in the same timestamped sensor row.
- Assign a monotonically increasing sequence number and timestamp.
- Perform a stationary gyroscope-bias calibration when requested.
- Optionally calculate an online relative-angle estimate for telemetry.
- Continuously stream versioned newline-delimited packets over USB serial.
- Report errors or calibration state rather than silently fabricating values.

### R4 responsibilities

- Validate and monitor the continuous ESP32 stream.
- Control the countdown and select exact recording windows.
- Save accepted raw recordings and metadata permanently.
- Recalculate versioned derived values from raw data for reproducible training.
- Normalize flex readings, extract features, and resample sequences.
- Train, validate, load, and run the model.
- Stabilize live predictions and publish state to the dashboard.

The ESP32 is not the authoritative training-data store and does not decide the
gesture label. Keeping the raw stream on the R4 means preprocessing and model
experiments can change without reflashing the microcontroller or recollecting
all gestures.

## The most important terminology

Several different things can all be called a "sample." They must have distinct
names in the code and dashboard.

- **Channel:** one sensor value at one instant, such as `flex_index` or
  `gyro_z`.
- **Sensor row:** all channel values captured at one instant.
- **Timestep:** one sensor row used by a sequence model after any resampling.
- **Recording:** one complete labeled capture of a gesture. One recording is
  one independent training example.
- **Feature:** a number given to the model after processing a recording, such
  as a median, standard deviation, or one value in a flattened sequence.
- **Session:** a group of recordings collected during one setup period. A new
  session should be created after removing and replacing the glove, rewiring,
  recalibrating, or collecting on another day.

This distinction prevents the most common data-counting mistake: adjacent rows
inside one recording are not independent training examples.

## Input-channel roadmap

| Phase | Hardware inputs | Raw recorded channels | Initial model channels |
| --- | --- | ---: | ---: |
| Friday: static flex | Five flex sensors | 5 | 5 |
| Dynamic flex | Five flex sensors | 5 | 5 |
| One hand IMU | Five flex + one MPU6050 | 11 | 8 |
| Hand and forearm IMUs | Five flex + two IMUs | 17 | Experiment-dependent |
| Extended arm tracking | Five flex + three IMUs or an external reference | 23 or more | Experiment-dependent |

With one MPU6050, the eleven raw channels are:

```text
flex_thumb, flex_index, flex_middle, flex_ring, flex_pinky,
gyro_x, gyro_y, gyro_z,
accel_x, accel_y, accel_z
```

The first one-IMU model will deliberately select only eight channels:

```text
flex_thumb, flex_index, flex_middle, flex_ring, flex_pinky,
gyro_x, gyro_y, gyro_z
```

The accelerometer channels should still be recorded in the immutable raw data.
Reading them costs little because they come from the same IMU transaction, and
keeping them lets us test their usefulness later without recollecting every
gesture.

The future IMU packet can also contain a three-axis online relative-angle
estimate. This is derived telemetry, not a replacement for the raw gyroscope:

```json
{
  "schema_version": 2,
  "sequence": 4382,
  "timestamp_us": 87640000,
  "flex": [432, 618, 502, 711, 355],
  "imu": {
    "gyro_dps": [12.4, -3.1, 7.8],
    "accel_g": [0.04, -0.11, 0.98],
    "relative_angle_deg": [4.2, -0.7, 2.1]
  }
}
```

Schema version 1 remains the five-flex-channel Friday packet. The IMU packet is
a later schema and must not expand Friday's scope.

## What the data dimensions actually mean

### Raw Friday recordings

The ESP32 target rate is 50 Hz. A three-second recording therefore contains
approximately:

```text
50 rows/second x 3 seconds = 150 raw sensor rows
150 rows x 5 flex channels = 750 raw scalar readings
```

Those 750 readings are stored, but Friday's Random Forest does not receive all
750 values directly. The static baseline calculates the median and standard
deviation of each normalized flex channel:

```text
5 channel medians + 5 channel standard deviations = 10 model features
```

Therefore, one three-second recording becomes one ten-feature training example.

### Future dynamic recordings

For dynamic signs, the order of the readings matters. A future preprocessing
step can trim the motion and resample every gesture to 30 timesteps.

With five flex channels:

```text
30 timesteps x 5 channels = 150 sequence values
```

With the first eight-channel flex-plus-gyro model:

```text
30 timesteps x 8 channels = 240 sequence values
```

If a Random Forest is used, those values can be flattened into a 240-value
feature vector, possibly with additional engineered features. The model would
still receive **one example per recording**, not 30 independent examples.

Thirty timesteps is a model representation choice. It does not require the
ESP32 to sample at only 10 Hz. Recording at 50 Hz preserves the motion and lets
the R4 resample consistently afterward.

## Dashboard-guided data collection

The dashboard should make each recording an intentional, reviewable action.

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Countdown: Start recording
    Countdown --> Recording: after 500 ms
    Recording --> Review: after 3 seconds
    Review --> Saved: Accept
    Review --> Idle: Discard and retry
    Saved --> Idle: Ready for next recording
```

### Collection flow

1. The user selects a gesture label and confirms the collection session.
2. The user clicks **Start recording**.
3. The dashboard shows a 500 ms countdown so the user can prepare.
4. The R4 records exactly three seconds of validated ESP32 packets.
5. The dashboard reports packet count, dropped packets, and recording quality.
6. The user accepts the recording or discards it and tries again.
7. An accepted recording is saved as a new immutable raw artifact.

The 500 ms countdown is preparation time and must not be included in the
training recording. The dashboard should show clear `IDLE`, `COUNTDOWN`,
`RECORDING`, `REVIEW`, and `SAVED` states so it is impossible to mistake when
data is being captured.

### Recording metadata

Every accepted recording should include at least:

- Recording identifier
- Gesture label
- Session identifier
- Participant identifier or anonymous participant code
- Start time and duration
- Sensor schema and enabled channels
- Actual packet count and measured packet rate
- Calibration identifier
- Hardware configuration identifier
- Notes about glove fit or collection problems

Raw recordings remain immutable and stay out of Git. Cleaning, trimming,
normalization, resampling, and feature extraction produce derived artifacts;
they never overwrite the original recording.

## How training works

### Friday static-handshape model

For each accepted recording:

1. Validate the packet sequence and five-channel schema.
2. Normalize every flex reading using the active straight/bent calibration.
3. Remove any explicitly configured transition margin if testing shows it is
   necessary.
4. Calculate each channel's median and standard deviation.
5. Attach the known gesture label.
6. Add the resulting ten-feature example to the training dataset.

A Random Forest then learns a group of decision trees. Each tree asks questions
such as whether a finger's median bend is above a learned threshold. The forest
combines the trees' votes to predict the most likely gesture. Its
`predict_proba` output is a model score, not a guarantee that the reported
percentage is a perfectly calibrated probability.

### Repeated recordings

One three-second recording per gesture is not enough. We need many independent
recordings of each gesture, ideally across multiple sessions. Between
recordings, the user should relax and remake the sign instead of holding the
same pose continuously. That introduces realistic variation in finger
placement and glove fit.

The eventual recording count per class is an experiment parameter, but the
dataset should remain approximately balanced so one label does not dominate the
model merely because it has more examples.

### Train/test separation

Training and evaluation must be split by complete recording session or
participant. Adjacent sensor rows from the same recording must never be randomly
divided between training and testing. Doing that would leak nearly identical
measurements into both sets and create unrealistically high accuracy.

At minimum, evaluation should report:

- Per-class precision and recall
- Per-class F1 score
- Confusion matrix
- Total held-out accuracy
- Number of recordings and sessions per class
- Model feature schema and channel order

## Static recognition versus dynamic recognition

### Static handshapes

For a static handshape, the order of rows is usually less important than the
stable bend of each finger. Summary statistics are therefore a small and
appropriate baseline. Live recognition uses a short rolling window and
repeated agreement before confirming a result.

### Dynamic gestures

For a dynamic gesture, motion order is part of the sign. Replacing the entire
recording with medians would destroy that information. Dynamic preprocessing
should instead:

1. Detect when meaningful motion begins.
2. Detect when the motion ends.
3. Extract the complete gesture segment.
4. Resample the segment to a fixed number of timesteps, such as 30.
5. Preserve channel order and timestep order.
6. Classify the complete segment.

This is more reliable than repeatedly treating every partially filled rolling
window as though it contained a complete dynamic sign.

## Live recognition

### Rolling data buffer

The live runtime keeps a fixed-length buffer of recent sensor rows:

1. Fill the buffer until a complete window exists.
2. When a new row arrives, remove the oldest row.
3. Append the new row.
4. Calculate the current model representation.
5. Run inference at a fixed interval.

The ESP32 can continue streaming at 50 Hz without forcing the R4 to classify 50
times each second. An initial inference rate around 10 Hz—one prediction every
five packets—reduces duplicate work while remaining responsive.

### Stable output state machine

Raw model predictions should not immediately become confirmed signs. The
runtime needs the following states:

```mermaid
stateDiagram-v2
    [*] --> Armed
    Armed --> Candidate: score above threshold
    Candidate --> Armed: label changes or score drops
    Candidate --> Confirmed: repeated agreement
    Confirmed --> WaitingForNeutral: emit sign once
    WaitingForNeutral --> Armed: neutral pose is held
```

The important rules are:

- Reject predictions below a configurable score threshold.
- Require the same candidate for several consecutive inference cycles.
- Emit a confirmed sign only once while it is held.
- Apply a short cooldown after confirmation.
- Require a neutral pose before the same sign can fire again.
- Expose candidate, score, agreement progress, cooldown, and neutral state on
  the dashboard.

This prevents one held pose from producing the same letter or word repeatedly.

## What one MPU6050 can and cannot tell us

### Gyroscope

The gyroscope measures angular velocity around X, Y, and Z. It can help identify
the pattern and direction of wrist rotation. Integrating angular velocity can
estimate changing orientation, but small bias errors accumulate and cause
drift.

For one axis, the basic discrete update is:

```text
relative_angle[t] = relative_angle[t-1]
                  + (angular_velocity[t] - estimated_bias) * delta_time
```

The units must be consistent: degrees per second produces degrees, while
radians per second produces radians. The timestamp-derived `delta_time` must be
used instead of assuming that every packet arrived at exactly the target rate.

The ESP32 may send both bias-corrected raw angular velocity and an online
integrated-angle estimate. The R4 should retain both and recompute a
recording-relative angle from the raw gyroscope for training. Recomputing on
the R4 makes the exact bias, reset, filtering, and integration algorithm
versionable. At the start of each recording, the derived model angle is reset
to zero, even if the ESP32's continuously running telemetry angle is not zero.

This calculation is straightforward, but reliable output still requires a
stationary bias measurement, accurate timestamps, known axis orientation, and
drift management. For a short three-second gesture, recording-relative angles
are substantially more practical than attempting long-term absolute
orientation.

### Accelerometer

The accelerometer is not a reliable source of absolute hand position. Turning
acceleration into position requires two integrations, so sensor bias and noise
grow rapidly into large position errors.

However, the accelerometer is not useless. It can help with:

- Estimating the gravity direction and correcting roll/pitch drift
- Detecting motion onset and completion
- Detecting short translation impulses
- Separating some rotational and translational motion patterns
- Comparing gyro-only and fused-orientation models later

Therefore, the initial one-IMU model can use eight selected channels while the
raw recorder retains all eleven channels. Channel selection belongs in model
metadata rather than being permanently removed from firmware.

### Three-dimensional visualization

A rendered 3D hand is only a visualization unless its calculated joint values
are actually used as model features. Five flex sensors can drive approximate
finger-curl animations, and a hand-mounted IMU can rotate a virtual hand, but
that display does not prove the real hand's absolute position is known.

One hand-mounted IMU can classify characteristic motion patterns. It cannot
reconstruct a drift-free path through space or determine the entire arm pose.
Two IMUs can estimate the hand's orientation relative to the forearm. A third
upper-arm or torso reference adds more of the kinematic chain, but long-term
absolute position still requires careful calibration or an external reference
such as a camera or beacon system.

## Gesture examples

### Milk

The sign for milk primarily uses repeated hand opening and closing. Its changing
finger bends may therefore be recognizable as a flex-only dynamic sequence.
It is a useful candidate for the dynamic-flex phase before any IMU is added.

### Letter J

The letter J combines the pinky-forward `I` handshape with a wrist movement
that traces the letter. The flex channels can identify the underlying
handshape, while a hand-mounted gyroscope can capture the wrist-rotation
pattern. This makes J a useful experiment for the first eight-channel
flex-plus-gyro model.

That model would classify a motion pattern; it would not reconstruct an exact
three-dimensional J-shaped trajectory.

## Development phases and checkpoints

### Phase 0 — Friday lean prototype

**Hardware:** five flex sensors, ESP32, USB serial, and R4.

**Recognition:** a deliberately small vocabulary of distinct static
handshapes.

**Model:** recording-level median and standard-deviation features with a Random
Forest baseline.

**Checkpoint:** stop when the real hardware path can collect labeled
recordings, train with a session-held-out split, and confirm live static
predictions once per neutral-reset cycle in the dashboard.

### Phase 1 — Dynamic flex

Add gesture start/end detection, sequence trimming, resampling, and dynamic
classification using the existing five flex channels. Use a sign such as milk
to determine whether flex-only temporal information is sufficient.

### Phase 2 — One hand IMU

Record all six MPU6050 axes, begin with five flex plus three gyro channels as
the eight model inputs, and test motion-dependent signs such as J. Compare the
eight-channel model against variants that use accelerometer or fused
orientation features.

### Phase 3 — Hand and forearm IMUs

Use relative hand-to-forearm orientation to distinguish signs that depend on
wrist position and forearm movement. This phase requires explicit sensor-frame
alignment and calibration.

### Phase 4 — Extended arm positioning

Only pursue this if the vocabulary genuinely depends on upper-arm or body
location. Evaluate a third IMU and/or an external positional reference rather
than assuming inertial double integration will provide reliable absolute
position.

## Model and dataset versioning

Every saved model should declare:

- Model version
- Expected sensor schema
- Ordered model-channel list
- Recording preprocessing version
- Window duration or resampled timestep count
- Ordered feature names
- Calibration requirements
- Training sessions and held-out sessions
- Class label list
- Evaluation metrics
- Score threshold and confirmation settings used during validation

The runtime must reject a model whose channel order or preprocessing schema does
not match the live pipeline. It must never silently guess missing channels.

## Decisions recorded here

- Friday remains flex-only and static-handshape focused.
- ESP32 acquisition remains 50 Hz; future models may resample recordings.
- The ESP32 continuously acquires and streams sensor data; the R4 selects,
  labels, and permanently saves training recordings.
- A future IMU stream retains raw gyroscope velocity and may also include an
  ESP32-calculated online relative-angle estimate.
- The R4 recomputes recording-relative angles from raw gyroscope data so the
  training transformation is reproducible and reset for every gesture.
- One complete recording is one independent training example.
- Friday's static model uses ten summary features, not a flattened 750-value
  recording.
- A later one-IMU v1 model uses eight selected channels and 240 values if its
  dynamic recording is resampled to 30 timesteps.
- All eleven one-IMU raw channels are retained even if the first model excludes
  accelerometer data.
- Static and dynamic recognition use different preprocessing logic.
- Live output requires repeated agreement, cooldown, and neutral re-arming.
- An IMU helps recognize motion patterns but does not provide trustworthy
  absolute hand position by itself.
- Raw recordings remain immutable, outside Git, and are split for evaluation at
  the recording-session level.

## References and ideas taken from the Gill003 project

The [Gill003 Smart Sign Language Translator Glove](https://github.com/Gill003/Smart-Sign-Language-Translator-Glove)
is useful as a proof that five flex channels and one MPU6050 can drive both
classification and a hand visualization. Its high-level sensor arrangement and
rolling-window idea inform this design, but its implementation is not copied.

Important differences in this project are:

- The R4 owns training, inference, persistence, and the dashboard.
- The ESP32 is a dedicated sensor controller connected through USB serial.
- Data collection is dashboard-guided and stored as immutable recordings.
- Train/test separation occurs at the recording-session level.
- The Friday prototype does not include an IMU or 3D visualizer.
- Later model-channel selection is explicit and versioned.

Additional technical references:

- [TDK InvenSense MPU-6000/MPU-6050 product specification](https://invensense.tdk.com/wp-content/uploads/2015/02/MPU-6000-Datasheet.pdf)
- [Discussion of drift in inertial position estimation](https://arxiv.org/abs/1311.4572)
- [ASL fingerspelling notes, including the moving letter J](https://www.lifeprint.com/asl101/pages-layout/fingerspelling.htm)
- [ASL sign notes, including milk](https://www.lifeprint.com/asl101/topics/signingnotes.htm)

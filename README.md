# NASA AirSTAR T-2 Digital Twin

A Python digital twin of NASA's **T-2 research aircraft**. It simulates how the aircraft pitches up and down after a disturbance, adds realistic sensor noise, estimates the true motion with a **Kalman filter**, and flags problems with a **health monitor**. Everything can be watched live in a browser dashboard.

![Digital twin demo](records/demo_project.gif)

---

## What is this?

The T-2 is a 5.5% scale model of a passenger jet that NASA Langley flew in its **AirSTAR** program. NASA used it to test dangerous situations, such as strong turbulence and loss of control, without risking a pilot.

This project rebuilds one part of that aircraft's behaviour: the **short-period motion**. This is the quick nose-up/nose-down bobbing a plane makes after a gust or a sudden elevator input, before its speed has time to change. It is the motion that decides how "steady" an aircraft feels.

It is **not** a full flight simulator. It only covers this pitching motion, and that keeps the model small, fast and easy to check.

---

## What it does

1. **Simulates the aircraft:** solves the pitching equations of motion step by step (RK4 method, every 0.02 s), using NASA's real flight-test data.
2. **Adds disturbances:** applies a vertical wind gust, or starts the aircraft from a small upset.
3. **Fakes real sensors:** adds noise and bias to the clean data, as real gyros and accelerometers would.
4. **Estimates the true state:** a Kalman filter recovers the real motion from the noisy sensor readings.
5. **Monitors health:** a rule-based checker marks each moment as **HEALTHY**, **WARNING** or **CRITICAL**.
6. **Shows it live:** a browser dashboard with a 3D aircraft, live charts and health gauges.

---

## Key numbers

| Item | Value | Source |
|---|---|---|
| Aircraft | NASA GTM T-2, 5.5% scale, twin jet | NASA/TM-2017-219795 |
| Wingspan / mass | 2.09 m / 23.9 kg | NASA/TM-2017-219795, Table 1 |
| Flight condition (Flight 41) | 42.4 m/s, 374 m altitude, 4.08° angle of attack | AIAA 2015-2704, Table 2 |
| Aerodynamic data | Lift and pitch derivatives with uncertainties | AIAA 2015-2704, Table 3 |
| **Natural frequency (model)** | **7.11 rad/s** (Flight 41), 6.47 rad/s (Flight 15) | Calculated by this project |
| **Damping ratio (model)** | **0.43** (Flight 41), 0.45 (Flight 15): stable | Calculated by this project |
| Telemetry | 15 channels at 50 Hz | This project |
| Scenarios | 6 | This project |
| Tests | 403 total, 400 passing | This project |

The frequency and damping come from `scripts/validate_short_period.py`. They have **not yet been compared with NASA's own published values**; this is listed under Limitations.

---

## Demos

### Gust response
![Gust response](records/flight_41_gust_response.gif)

The aircraft flies into a sudden updraft. The nose is pushed up, then the aircraft's natural stability pulls it back down, and the motion dies out with no pilot input.

### Recovery from a small upset
![Free response](records/small_disturbance_free_response.gif)

The aircraft starts slightly disturbed (1 m/s vertical speed, 0.01 rad/s pitch rate) with the elevator fixed. It wobbles and settles back to steady flight, which shows the model is stable.

### Instability and health alarms
![Instability response](records/instability_response.gif)

A test case where the damping is made unstable on purpose, so the oscillation grows instead of dying out. The health monitor picks this up and moves from **HEALTHY** to **WARNING** to **CRITICAL**.

### 3D view check
![3D environment check](records/enviroment_check_movement.gif)

Checks that the 3D aircraft in the dashboard moves the right way: nose up is shown as nose up, with no flipped axes.

---

## How it works

```
config.yaml (NASA aircraft data)
        ↓
Aircraft + atmosphere + aerodynamics models
        ↓
Simulator (RK4) + wind gust  →  telemetry CSV (15 channels)
        ↓
Sensor model (adds noise and bias)
        ↓
Kalman filter (estimates the true motion)
        ↓
Health monitor (HEALTHY / WARNING / CRITICAL)
        ↓
Browser dashboard (3D aircraft + live charts)
```

---

## Folder structure

| Folder / file | What it contains |
|---|---|
| `config.yaml` | All aircraft data and settings, each with its source |
| `main.py` | Runs a simulation scenario from the command line |
| `models/` | Aircraft, atmosphere, aerodynamics, gust and pitching equations |
| `simulation/` | RK4 simulator and the list of scenarios |
| `sensors/` | Sensor noise and bias model |
| `digital_twin/` | Kalman filter, health monitor and the full pipeline |
| `dashboard/` | Python web server and browser dashboard |
| `scripts/` | Validation script (frequency and damping) |
| `tests/` | Automated tests |
| `data/processed/` | Output CSV files from simulation runs |
| `records/` | Demo GIFs and videos |

---

## How to run

**1. Install Python 3.9 to 3.12**, then download the project:
```bash
git clone https://github.com/kartik6388k-tech/NASA-AirSTAR-T-2-Digital-Twin.git
cd NASA-AirSTAR-T-2-Digital-Twin
pip install -r requirements.txt
```
Only two packages are needed: `PyYAML` and `pytest`.

**2. Run a simulation**, for example the gust case:
```bash
python main.py --scenario flight_41_gust_response_run
```
Results are saved in `data/processed/flight_41_gust_response_run.csv`.

Other scenarios:
```bash
python main.py --scenario small_disturbance_free_response
python main.py --scenario flight_41_reference_condition_run
```

**3. Open the dashboard:**
```bash
python dashboard/app.py
```
Then go to `http://127.0.0.1:8000` in your browser, pick a run and press **Play**.

**4. Check the frequency and damping:**
```bash
python scripts/validate_short_period.py config.yaml
```

**5. Run the tests:**
```bash
python -m pytest tests/ -v
```

---

## Current status of the tests

**400 of 403 tests pass.** They cover the atmosphere model, aerodynamics, unit conversions, the simulator, the Kalman filter, the health monitor and the dashboard API.

**3 dashboard playback tests currently fail** (in `tests/test_dashboard.py`). When playback reaches the end of a run, the frame counter stays at 0 when it should stop at the last frame. The simulation and the health monitor are not affected. This is the next bug to fix.

---

## Limitations

- **Pitch motion only:** no roll, yaw or speed changes. This is not a full 6-degree-of-freedom simulator.
- **Simple gust:** the gust is a single smooth bump (a "1-cosine" shape), not continuous random turbulence.
- **No engine model:** NASA did not publish the engine data, so the engines are not simulated rather than guessed.
- **Simplifying assumptions:** small angles, constant forward speed and standard atmosphere.
- **Simple estimator:** a basic linear Kalman filter, not NASA's more advanced filter-error method.
- **Not yet checked against NASA:** the frequency and damping above still need to be compared with NASA's published results.

---

## References

1. Grauer, J. A. & Morelli, E. A. (2015). *A New Formulation of the Filter-Error Method for Aerodynamic Parameter Estimation in Turbulence.* AIAA Paper 2015-2704. [NASA NTRS](https://ntrs.nasa.gov/citations/20160006007): source of the Flight 41 and Flight 15 data.
2. Grauer, J. A. & Boucher, M. J. (2020). *Aircraft System Identification from Multisine Inputs and Frequency Responses.* Journal of Guidance, Control, and Dynamics, Vol. 43, No. 12. [NASA NTRS](https://ntrs.nasa.gov/citations/20205003364)
3. Grauer, J. A. (2017). *Position Corrections for Airspeed and Flow Angle Measurements on Fixed-Wing Aircraft.* NASA/TM-2017-219795: aircraft geometry and mass.
4. Cox, D. E., Cunningham, K. & Brian, G. (2010). *AirSTAR: Simulation and Reduced-Scale Flight Test Facility.* NASA Langley Research Center.
5. Tang, L. et al. (2009). *Methodologies for Adaptive Flight Envelope Estimation and Protection.* NASA Langley Research Center.

---

## License

MIT License. All NASA flight data and aircraft geometry come from NASA's public technical reports.

**Author:** Kartik Kushwaha

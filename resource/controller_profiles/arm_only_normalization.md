# Arm-only normalization defaults

`defaults.yaml` applies arm-only physical-tolerance weighting automatically to
all six NAMOR (`Ours*`) simulation controller variants. No extra tuning profile
needs to be loaded. Vehicle weights, decay settings, grasper gains, effort limits,
controller equations and model exports remain unchanged. The hardware (`real`)
profile retains its previous weights.

The engineering scales are 5 degrees for joint position and 10 degrees/s for
joint velocity. Starting from the original arm weights, the profile divides
`a1` by the squared position scale, `a2` by the squared velocity scale, and
`a12` by their product, using radians. `ac` is unchanged. These default coefficients
are already normalized; do not apply the scaling a second time.

After sourcing the workspace, locate the installed defaults with:

```bash
ros2 pkg prefix --share simlab
```

Append `/controller_profiles/defaults.yaml` to that path. New simulation
controller instances use these weights automatically. Restart an existing
simulation to reload the installed defaults; a running controller does not
reload the YAML in its control loop. Explicit saved tuning profiles still
override defaults through the existing profile mechanism.

The original usage-example comparison found approximately 14% lower joint-error
RMS with unchanged vehicle trajectories in two deterministic 3-second cases.
SimLab retains its own vehicle decay scale and nominal dynamics; those usage
results are not a SimLab tracking-performance guarantee.

The existing CMake resource-directory install includes these defaults. No controller
or dynamics function regeneration is needed for these runtime weights.

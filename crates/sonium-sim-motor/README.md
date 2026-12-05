# sonium-sim-motor

Showcase simulations of the GEO_30MM 12-slot, 14-pole permanent-magnet motor:
operating points, current-angle sweeps, MTPA, steady thermal and rotor-stress checks.

```bash
cargo run --release -p sonium-sim-motor --bin motor-sim -- point
```

## Website demo

Generate the magnetic flux density movie through the existing VTU, PyVista,
Blender and ffmpeg pipeline:

```bash
python3 scripts/website_demos.py motor
```

This registers the movie in the website demo catalog and writes the poster,
WebM and MP4 to the sibling website's `public/demos6/motor` directory.
The movie shows one solved electrical period at 60 A rms, zero current angle,
15,000 rpm and 120 °C coil temperature, slowed to 12 frames per second.
Color represents the area-weighted element mean of magnetic flux density
magnitude in tesla, with a fixed scale across frames. Rotor coordinates and
sliding-band connectivity are reconstructed for each solved angle.

To export only the simulation data:

```bash
cargo run --release -p sonium-qa --features qa-binaries \
  --bin qa-website-demos -- motor /tmp/sonium-motor-demo
```

The output includes VTU frames, `manifest.json` with physical times in seconds,
and `motor-report.json` with the operating point, signed torque and losses.
The motor CLI reports positive shaft power during motoring and negative shaft
power when the rotor drives the machine. Its signed electrical input estimate
adds the modeled iron and DC copper losses to shaft power. Efficiency is
shaft output divided by electrical input during motoring, and electrical
output divided by shaft input during regeneration.

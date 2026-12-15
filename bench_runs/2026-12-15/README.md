# Bench log — 15 December 2026

Ten executor checks in Yerevan local time (UTC+04:00) produced seven successes, three failures and 17 saved mono8 frames. The five-mask registration at 15 Vpp showed that the camera preserves left and right and reverses top and bottom relative to the SLM raster.

## Run record

| Local time | Check | Observation |
|---|---|---|
| 13:19:16 | [Laser status](20261215-131916-laser/result.json) | Passed. The controller reported shutter open, emission on and 1.252 W. This is controller telemetry. |
| 13:19:29 | [Generator status](20261215-131929-generator/commands.jsonl) | Passed. RIGOL DG812, serial DG8A265103083. CH1 on, CH2 off, 2.5 Vpp sine at 7000 Hz, zero offset, Hi-Z, modulation off. The status check issued queries only. |
| 13:20:01 and 13:24:57 | [Camera attempt 1](20261215-132001-camera/result.json) and [attempt 2](20261215-132457-camera/result.json) | Both failed during open with `(InvalidOperationException) Camera not connected.` The executor skipped the status step and recorded camera cleanup. These folders contain only the plan and result. |
| 14:05:39 | [Doctor, draft registry](doctor/140539-draft.log) | Python 3.9.19, administrator privileges, NumPy 1.26.4, imports, SDK files, LUT hash and device visibility passed. The sole failure was the empty registry sign-off. |
| 14:05:50 | [Camera status after index-open fix](20261215-140550-camera/commands.jsonl) | Passed at index 0, serial A0805E3B. Acquisition was off. The camera reported mono8, 1688 × 792, 30 fps, 10000 ms timeout and an enabled acquisition-start trigger with software source. |
| 14:35:57 | [Doctor, signed registry](doctor/143557-verified.log) | All 15 checks passed, including the bench sign-off by Nikita Marinin. |
| 14:36:40 | [First frame attempt](20261215-143640-frame/result.json) | Failed during capture with `(InvalidOperationException) Live was already been started by another application.` Camera cleanup completed. The run saved neither a frame nor a per-call SDK trace. The failing SDK call and root cause remain unknown. |
| 14:53:59 | Process and lock inspection | The read-only process query found no matching Python, Pythonw, Jupyter, Player, Maestro or LabGate process, executor console or executor lock at the time of inspection. This observation was made after the failure. |
| 15:01:07 | [Traced frame](20261215-150107-frame/camera-sdk.jsonl) | Passed. Opening state was 4104 × 3000, acquisition off, all available triggers disabled. The write of `acquire=True` and its readback succeeded. Two preflight reads advanced the counter to 2. The saved frame advanced it to 3. The trace ends with successful close. |
| 15:08:54 | [SLM open check](20261215-150854-slm/result.json) | Passed. The geometry read back as 1920 × 1152. The executor closed the SDK after the check. |
| 15:09:19 | [Uniform-mask plan](20261215-150919-mask/result.json) | Passed. After operator confirmation, the executor displayed the [zero-valued mask](20261215-150919-mask/masks/uniform_0.npy) and captured a frame at counter 4. Camera and SLM cleanup completed. The maximum was 8 DN. |
| 15:29:33–15:35:25 | [Transparent-cell registration](20261215-152933-registration/result.json) | Passed. Five masks, three frames each. CH1 started OFF, reached 15 Vpp at 7 kHz and finished ON at 0.5 Vpp at 7 kHz. |

## Images

All 17 archived captures are lossless compressed NumPy arrays. Load the `frame` key with `np.load(path, allow_pickle=False)["frame"]`. The original records retain their references to live-run `.npy` frames. The archived frames use the same stems and the `.npz` extension. All arrays were compared pixel-for-pixel with their sources.

| Capture | Shape (rows × columns) | Min / mean / max (DN) | Saturated at 255 | Preview |
|---|---|---|---|---|
| [Camera only](20261215-150107-frame/frames/full_000000.npz) | 3000 × 4104 | 0 / 5.57419 / 183 | 0 pixels | [Linear](20261215-150107-frame/frames/full_000000_linear_p99_9.png) · [Log](20261215-150107-frame/frames/full_000000_log_p99_9.png) |
| [After uniform mask](20261215-150919-mask/frames/full_000001.npz) | 3000 × 4104 | 0 / 0.0003101 / 8 | 0 pixels | [Linear, sparse-pixel preview](20261215-150919-mask/frames/full_000001_linear_peak.png) |

The two earlier checks have 1026 × 750 previews. The camera-only previews map the 99.9th percentile (73 DN) to white before 4× downsampling. In the uniform-mask capture, only 3781 of 12,312,000 pixels were nonzero, so the 99.9th percentile was zero. Its preview uses the maximum in each 4 × 4 block and stretches 0–8 DN to 0–255 to keep those pixels visible. The two previews have different intensity scales.

## Five-mask registration

Nikita Marinin approved raising the generator maximum from 12 to 15 Vpp on 15 December for the transparent-cell test. The initial readback showed both channels OFF, with CH1 configured for 2.5 Vpp. After confirmation, CH1 reached 15.0 Vpp at 7000 Hz and held for 120 s before imaging. The return sequence completed through CH1 OFF for 60 s, then 0.01 Vpp for 30 s, then 0.5 Vpp for 120 s. Final readback showed CH1 ON at 0.5 Vpp and 7000 Hz, CH2 OFF. [Stage times and generator readbacks](20261215-152933-registration/summary.json)

![Five camera captures with a common linear 0–255 DN scale, full frames above and the same crop below](20261215-152933-registration/registration-overview.png)

The overview uses the first saved frame of each mask. Both means below are averages over the three raw frames. Each bright box encloses every pixel strictly above half that frame's maximum. The box mean includes every pixel in that rectangle. Coordinates are zero-based camera pixels `(x0, y0, x1, y1)`, with the right and bottom edges excluded. The origin is at the upper left.

| Mask | Whole frame (DN) | Bright box (DN) | Bright box, first frame | Box changes in frames 2 and 3 | Camera pattern |
|---|---:|---:|---|---|---|
| Flat zero | 0.30078 | 1.38595 | (431, 1010, 1225, 1850) | Bottom edge 1853, then 1852 | Dark field with faint localized signal and no illuminated zone. |
| Full grid | 23.28675 | 158.23216 | (427, 790, 2530, 1578) | Same in frame 2. Left edge 426 in frame 3. | Four bright horizontal bands. The four columns within each row merge. |
| Zone 0 | 1.87956 | 173.59989 | (842, 801, 1268, 1018) | Same in all three | One rectangle at the upper left of the grid. |
| Zone 3 | 1.70591 | 241.04035 | (2097, 792, 2523, 943) | Same in all three | One rectangle at the upper right. |
| Zone 12 | 1.93564 | 150.38381 | (429, 1397, 1277, 1577) | (429, 1396, 1277, 1576), then (849, 1420, 1277, 1576) | One rectangle at the lower left. |

The dominant rectangles in the first frames are centered near camera pixels (1055, 880), (2310, 868) and (1063, 1496) for zones 0, 3 and 12. These are the centers of the largest four-connected above-threshold regions' bounding boxes. On the SLM those zones are bottom left, bottom right and top left. The three correspondences establish a vertical flip with left and right preserved. The equal-code grid has no gaps between adjacent SLM columns. Each capture resolves four rows, with no visible boundaries separating 16 individual rectangles. [SLM geometry](../../src/experimental_system/scientific_core/slm_masks.py)

A few above-threshold pixels away from the main rectangle expand the zone 12 box in frames 1 and 2. Its three box means are 107.14, 107.11 and 236.90 DN even though the rectangle stays in place. Zone 0 also has a small outlying cluster. About 7.64% of all full-grid frame pixels reach 255 DN, so the brightest signal is clipped. Use the common-scale overview for visual brightness comparisons. The archived individual previews use per-frame contrast. [Per-frame measurements](20261215-152933-registration/summary.json)

## Changes used on the bench

| Local commit | Change |
|---|---|
| `693e1fc` | Test registry hashes with both LF and CRLF checkouts. |
| `6b2d058` | Open the Celera by assigning its index before reading the serial. Capture in free-run with a synchronous read and restore camera state on close. |
| `88aa770` | Wait after a mask write and discard the first synchronous read. |
| `27e4a6f` | Update bench instructions for the indexed camera workflow. |
| `1e9b2e0` | Put the free-run settings in the draft registry: 2000 ms timeout, two preflight frames, 100 ms after a mask write and one discarded read. A failed read ends capture. |
| `b0922e5` | Record Nikita Marinin's sign-off, regenerate and check the export, and update the example plan hash. |
| `17686e7` | Trace SDK calls, readbacks, opening state, exceptions and loaded module paths in the run folder. |
| `01cb74b` | Commit the trace-only correction used in the successful frame run and the regression test for identical traced and untraced SDK sequences. The executor suite passed 241 tests. |
| `ad2cb3b` | Archive the earlier bench checks and the first two saved frames. |
| `fe4f524` | Raise the verified generator maximum to 15 Vpp with Nikita Marinin's approval. |
| `b73f105` | Correct the signed generator range description and regenerate the registry and example plan pin. |
| `4cd7331` | Add the five-mask registration check, generator readbacks, stage times and raw-frame statistics. |

The signed registry SHA-256 was `518c4612383d1206f4c13f19ae533e3cf1ba06ef4cb6353d7222af1ce91b0d92`. The successful frame used the camera DLL from `myenv`. The later successful start did not establish a fix for the earlier “Live” exception.

The registration plan pins the updated registry SHA-256 `a5f4a89cb0b46a8f67c8fc7ff5c65f8955b19f31894d7dd3ede3bc119cb2b24e`. [Registration plan](20261215-152933-registration/plan.json)

## Tomorrow

The registration code was formatted with Black on the bench PC. The repository uses Ruff. Recheck formatting with Ruff on the developer laptop.

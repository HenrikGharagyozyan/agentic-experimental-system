# Bench log — 15 December 2026

Nine executor checks in Yerevan local time (UTC+04:00) produced six successes, three failures and two saved mono8 frames. The SLM opened and displayed a uniform zero mask. Spatial registration has no recorded result in today's check folders.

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
| — | Registration | No registration run, spatial correspondence measurements or fitted transform was found in the check folders. The uniform-mask run establishes that display and capture completed. |

## Images

Both archived captures are lossless compressed NumPy arrays. Load the `frame` key with `np.load(path, allow_pickle=False)["frame"]`. Original plan, command, result and capture records retain their original filenames, including references to live-run `.npy` frames. The corresponding archived frames use the same stem and the `.npz` extension. Both arrays were compared pixel-for-pixel with their source.

| Capture | Shape (rows × columns) | Min / mean / max (DN) | Saturated at 255 | Preview |
|---|---|---|---|---|
| [Camera only](20261215-150107-frame/frames/full_000000.npz) | 3000 × 4104 | 0 / 5.57419 / 183 | 0 pixels | [Linear](20261215-150107-frame/frames/full_000000_linear_p99_9.png) · [Log](20261215-150107-frame/frames/full_000000_log_p99_9.png) |
| [After uniform mask](20261215-150919-mask/frames/full_000001.npz) | 3000 × 4104 | 0 / 0.0003101 / 8 | 0 pixels | [Linear, sparse-pixel preview](20261215-150919-mask/frames/full_000001_linear_peak.png) |

Previews are 1026 × 750. The camera-only previews map the 99.9th percentile (73 DN) to white before 4× downsampling. In the uniform-mask capture, only 3781 of 12,312,000 pixels were nonzero, so the 99.9th percentile was zero. Its preview uses the maximum in each 4 × 4 block and stretches 0–8 DN to 0–255 to keep those pixels visible. The two previews have different intensity scales.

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

The signed registry SHA-256 was `518c4612383d1206f4c13f19ae533e3cf1ba06ef4cb6353d7222af1ce91b0d92`. The successful frame used the camera DLL from `myenv`. The later successful start did not establish a fix for the earlier “Live” exception.

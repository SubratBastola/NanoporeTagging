# NanoTag — NanoporeTagging on a lab server

NanoTag serves the NanoporeTagging workflow (Tagger_GUI → NeuralNetwork → clustering) from one lab
machine to any browser on the VPN. Every experiment holds 12–16 ABF recordings. Several people tag
the same annotation sets, and every edit records who made it. The NN and clustering run as
background jobs, and clustering produces the same outputs and HTML report as `clustering.py`.

```
 browser (VPN) ──HTTP :3389──▶ nanotag-web (gunicorn: Flask pages + Dash Tagger)
                                   │  reads only the visible time range
                                   ▼
                      /srv/nanotag/zarr   Tagger-filtered 10 kHz signal + min/max zoom levels (~2 % of ABF size)
                      /srv/nanotag/abf    original ABFs (the only raw copy)
                      /srv/nanotag/db     SQLite: users, experiments, annotation sets, events, edit history,
                                          jobs, clustering runs
                                   ▲
                      nanotag-worker ─── ingest · NN landmarks · clustering  (original .py code, unchanged)
```

---

## 1. Deploy

Tested on Ubuntu 24.04 (the ANIServer kernel 6.8 is 24.04). The server needs internet access during
install for apt and pip.

**Slow connections.** Pages, data and scripts are sent gzip-compressed (Flask-Compress, level 4), so
the 4.8 MB plotting library comes down as about 1.5 MB and is then kept by the browser. A clustering
report loads that same library instead of the copy inside the report file (when the versions match),
so opening a report over the VPN transfers well under 1 MB instead of over 5 MB. ABF, NPZ, ZIP and
Zarr files are not compressed again.

**Network model.** The web port is **3389** by default and is open to **all IP addresses**. Over the
VPN only SSH (22) and RDP (3389) reach the lab machine and IT will not open other ports, so NanoTag
takes over the RDP port and SSH stays for administration. That is safe here because the university
firewall already blocks outside traffic, so only people on campus or on the VPN can reach the server,
and everyone still has to log in. Nothing needs to be opened on the university firewall.

**Turn RDP off first.** If anything else holds port 3389, the installer stops before installing and
prints the commands. On ANIServer the RDP server is GNOME remote desktop (Wayland). From an **SSH**
session (this ends any RDP session):

```bash
sudo grdctl --system rdp disable
sudo systemctl disable --now gnome-remote-desktop
```

If remote desktop is per-user Desktop Sharing instead, switch it off under Settings → System →
Remote Desktop (for xrdp: `sudo systemctl disable --now xrdp`). To keep RDP, use `--port N`.

**Moving an existing 8050 install to 3389:** turn RDP off as above, then rerun
`sudo ./deploy/install.sh --allow-all` from the new release folder. It is idempotent: it keeps the
database, users and secret key, rewrites `NANOTAG_PORT` in `/etc/nanotag/nanotag.env` and replaces
the old ufw rule. `update.sh` alone keeps whatever port the env file already has.

```bash
# on your laptop
scp nanotag-0.1.40.tar.gz oguz@ANIServer:~

# on ANIServer
tar xzf nanotag-0.1.40.tar.gz
cd nanotag-0.1.40
sudo ./deploy/install.sh --allow-all --import-root /home/oguz/NanoporeTagging
```

`--import-root` is optional; it lets users import ABFs straight from that folder. To restrict access
to particular networks later, rerun the installer with `--allow <CIDR>` (repeatable) instead of
`--allow-all`; it replaces the previous NanoTag rule.

The script is idempotent, so running it again is safe. It:

- installs the OS packages it needs;
- creates the `nanotag` service account and adds you to its group;
- installs the code in `/opt/nanotag` and the data folders in `/srv/nanotag`;
- installs PyTorch (a CUDA build if an NVIDIA GPU is present, otherwise CPU) and the Python packages;
- writes `/etc/nanotag/nanotag.env` with a random secret key;
- creates the database and the **admin / admin2025!!** account;
- registers `best_opt_strict.pt` as the default model;
- installs the `nanotag-web`, `nanotag-worker` and nightly backup systemd services;
- opens port 3389 in ufw to all addresses (`--allow-all`) or only to the `--allow` networks;
- runs a health check.

Firewall behaviour:

- If `ufw` is already active, the port-3389 rule is added and nothing else changes.
- If `ufw` is inactive (the Ubuntu default), the port is already reachable. The rule is saved for
  later, and the script does not turn ufw on unless you add `--enable-ufw` (SSH is always allowed
  first). Use `--no-firewall` to leave the firewall untouched.

Then:

1. Open `http://<ANIServer-IP>:3389` from any computer on campus or on the VPN.
2. Log in as **admin / admin2025!!**, then change the password with **🔑 Change password** in the
   upper-left menu (a banner reminds you until you do).
3. Add people on the **Admin** page, or with `sudo nanotag-admin add-user alice`.
4. Optionally, run the acceptance test. It writes two synthetic 6-channel ABFs, runs ingest → Tagger →
   NN → clustering → exports, then cleans up (about 30 seconds):

   ```bash
   sudo -u nanotag /opt/nanotag/venv/bin/python /opt/nanotag/current/tests/acceptance_test.py --password '<admin password>'
   ```

Traffic is plain HTTP. Off campus it travels inside the encrypted VPN tunnel. On the campus network
itself it is unencrypted, so passwords cross the LAN in the clear. If that matters to you, put Caddy
or nginx in front with a certificate for HTTPS.

---

## 2. Everyday use

Everything starts from the **menu in the upper-left corner** of every page, including the Tagger:
🧪 Experiments · 📚 Annotation sets · 📈 Reports · ⚖ Compare (these three are not in the Tagger's short menu) · 📂 Import folder · 📁 Files · ⏱ Jobs · 🧠 Models · ⚙ Admin · users (admins only) · ❓ Help ·
🔑 Change password · 🚪 Log out. Below it is a list of **tools for the page you are on**. On an experiment
page, for example: Add ABF files, Import event CSV, Open Tagger, Run neural network, Run clustering,
Export, Jobs, Settings.

- **Experiments (home):** drop ABF files straight onto the page. The experiment is **worked out from the
  file name** and created if needed (see below). There are also one-click buttons on each experiment row. The list shows
  each experiment's number of annotation sets and HTML cluster reports and its creator; click the
  **Reports**, **Created** or **Creator** heading to sort by it (click again to reverse).
- **📚 Annotation sets** lists every set you can see, grouped by experiment, each with its id next to
  its name. Each set's QC corrections
  (QC_corrected_…) and its clones are indented under it. Columns: what made it (algorithm and
  checkpoint, Fix, import, manual), events, review required, flags (red flags and warnings, as Quality
  control counts them), modified in QC, suppressed, and the last change (who, when). Buttons on each
  row: 🔍 QC (a set with corrections opens them), 🏷 Tagger, 📊 Cluster, 🔧 Fix (Step 3a), ⚖ Compare (a
  set with its corrections in one click), ⧉ Clone and ⬇ CSV (more formats in the experiment's
  Annotations tab). Filter by name, id or experiment, or hide sets without events (remembered). The flag and "modified"
  counts fill in a moment after the page opens. In an experiment, **📚 Annotation sets** is the first
  entry of its sidebar, and its Annotations tab lists the sets in the same order.
- **📈 Reports** lists every HTML cluster report with its experiment and annotation set(s), newest first.
- **Experiment pages** have tabs:
  **Recordings · Annotations · Neural network / Fix · Clustering · Export · Jobs · Settings & access**.
- **📁 Files** is a browser for the server folders NanoTag can read. From it you can:
  - see which experiment each ABF is already in;
  - upload files and create folders in the incoming folder;
  - download files;
  - import ABFs or event CSV/XLSX files, either into a chosen experiment or **automatically**.

**📂 Import a folder (the fast way in).** Type or browse to a folder, e.g.
`/home/oguz/NanoporeTagging/SiO2_Tagging`, and press **Scan**. NanoTag shows a plan before changing
anything:

- every `.abf` is paired with its event file `<name>_event.csv` (also `_events.csv`, `.csv`, `.xlsx`);
- recordings are grouped into experiments by file name, so the DC, AC and AOM runs of one sample go
  into **one experiment**; each recording keeps its **condition** (DC / AC / AOM / AC-AOM / baseline);
- ABFs with an event file are ticked; ABFs without one (the `baseline` runs) are listed but not ticked.
  Buttons tick or untick a whole condition. The experiment name can be edited;
- ABFs are **used in place** by default: nothing is copied, and NanoTag never deletes files in your
  folders. (Copy, hard-link and move are also offered.)
- all event files go into one annotation set, **Event CSVs**, in that experiment.

Event files are matched forgivingly: case, doubled or non-breaking spaces, `_event`/`_events` and
Windows (Excel) encodings don't matter, and a CSV with any name is used if its `file_name` column names
exactly one ABF in the folder. Files that are not used are listed with the reason (e.g. a duplicate).
One unreadable file never stops the others; failures are listed in the job's log.

Scanning again later shows, per file, how many events NanoTag holds. **events missing** files are
ticked automatically; if the count differs from the file's rows, tick **replace events that differ
from the file** to re-read them (the old events stay in the edit history). Re-importing never
duplicates recordings or events, so you can add new runs to the same folder and import again. The same works from a terminal:
`sudo nanotag-admin import-folder /home/oguz/NanoporeTagging/SiO2_Tagging` (add `--dry-run` to only
show the plan, `--all` to include files without events).

NanoTag can only read folders an admin has allowed. To allow your data folder (once):

```bash
sudo /opt/nanotag/current/deploy/add-import-root.sh /home/oguz/NanoporeTagging
```

This gives the `nanotag` service read-only access to that folder and its sub-folders (the rest of
your home directory stays private) and restarts NanoTag. `--list` shows the allowed folders.

**Deleting.**
- **Experiments:** on Experiments, tick one or more and press **🗑 Delete selected…**, or use 🗑 on a
  row or "Delete experiment…" in an experiment's sidebar. A confirmation page shows exactly what goes
  (recordings, sets, events, clustering runs, ABF copies). NanoTag's own ABF copies are deleted too
  unless you untick that; files used in place are never deleted.
- **Analyses:** in an experiment, tick annotation sets (NN results are sets), clustering runs or
  recordings and press **🗑 Delete ticked …**, or use 🗑 on a row. **🧹 Clear finished jobs** tidies the
  job lists.
- Admins can delete anything. Other users can delete experiments they created and sets or runs they
  created (or anything in an experiment they created); locked sets only by admins.

**Automatic experiments.** The experiment name is the file name without its extension, without the
run number after the date, and without the trailing acquisition word (DC, AC, AC-AOM, AOM, baseline),
which is kept as the recording's condition. All 12–16
files of one day and sample therefore land in the same experiment:

```
2026_09_14_0001 B3S8-15 100 aM SiO2 DC.abf  ->  experiment "2026_09_14 B3S8-15 100 aM SiO2"
2026_09_14_0012 B3S8-15 100 aM SiO2 AC.abf  ->  experiment "2026_09_14 B3S8-15 100 aM SiO2"
```

The import screens show the guessed experiment before you confirm. Event CSVs imported automatically
send each row to the experiment that holds the ABF named in its `file_name` column. To change the
rule, set these in `/etc/nanotag/nanotag.env` and restart:

- `NANOTAG_EXPERIMENT_RUN` — a regex for the run number to drop (group 1 is kept);
- `NANOTAG_EXPERIMENT_STRIP` — a regex removed from the end of the name (group 1 is the condition);
- `NANOTAG_EXPERIMENT_PREFIX` — text added in front of the name.

**Sign-in and freshness.**
- Opening the server always shows the login page if you are not signed in. After signing in you land
  on the Experiments home, never in the middle of an earlier analysis.
- Sessions end when the browser closes, after 12 hours, and **whenever the server is updated**.
- Pages are never cached. Styles and scripts carry the release number, so browsers pick up an update
  immediately and no hard refresh is needed.

The steps below follow the experiment page's tabs.

### Step 1: Recordings

There are two ways to add ABFs:

- **Upload** in the browser. Files go up in 16 MB chunks. If the VPN drops, pick the same file again
  and the upload resumes where it stopped.
- **Import from a server folder.** This is fastest for 1.8 GB files. Copy them onto the server first,
  for example:
  `rsync -P *.abf oguz@ANIServer:/srv/nanotag/incoming/`
  (log out and back in once after install so the `nanotag` group applies). Then tick the files in the
  folder browser and choose copy, hard-link or move.

Each file is ingested in the background, taking about 1 minute and about 15 GB of RAM per 5-minute
file; 4 files run in parallel by default.

Channel roles default to **electrical = 0 (Ipatch), optical = 2 (Optical), opt-ref = 3 (OpticalRe)**.
You can change them per recording or for all recordings at once. The NN uses them too.

### Step 2: Annotation sets

An annotation set is a named collection of events across all recordings of the experiment.
Every set has an id, shown in a grey box next to its name on the 📚 Annotation sets page, the
Annotations tab and the Quality control page, and in the set pickers. `nanotag-admin` commands take
the id (two experiments can have sets with the same name). The Annotation sets filter also takes an
id (`46` or `id 46`).

- You can import the legacy CSV/XLSX files: Tagger event files, window lists, or NN `__predicted.xlsx`.
  Rows are matched to recordings by `file_name`, and unmatched rows are reported.
- You can create empty sets or copies of existing sets.
- **⧉ Clone** (on each set's row) makes a copy that is a set of its own: same kind, formulas and
  algorithm label, "clone of …" under its kind. It gets its own QC corrections (below), so two people
  can check the same events independently and Compare can put their corrections side by side.
- **Tagger** has the same five modes and O1–O3 / R1–R3 / E1–E4 labels as the desktop tool.
  - Every channel can be shown (checkboxes).
  - Wide views are min/max envelopes that preserve spikes; zoomed-in views show the exact 10 kHz
    samples. Zoom in before placing landmarks precisely.
  - Edits save immediately.
  - Other people's edits appear within about 10 seconds.
  - If two people edit the same event, the second save is refused with "changed by X".
  - "Color markers by author" and the author filter show who tagged what.
  - The events table shows only columns that have values, so imported window lists show their
    window start/end, and a **status** column says *window only*, *partial* or *tagged*. It is one
    scrolling list (no 25-row pages), so every event of the set — also in the all-files view — can be
    reached with the table's scrollbar.
  - "Show events by" hides only authors you untick: events from an author who is not in the list yet
    (the first events of an empty set, or a colleague who just started) are always drawn, and new
    authors join the list ticked.
  - **Show all files of the experiment** (tick box above the graph, off by default) lays every
    recording end to end, labelled by run and condition, with the table listing every file's events.
    Everything works there too — add events and windows, delete, drag guides, edit notes; each change
    is saved to the recording under it (an event's 7 points must be in one file). Unticking returns to
    the file in the middle of the view.
  - **Navigation:** ✋ **Pan** (top) drags all channels together in time with Y held; the cursor
    becomes a hand and a ✋ badge shows on the plot. Turning Pan on in Add Event, Add Window or Delete
    Events pauses that mode (the Mode box shows Zoom/Inspect); turning Pan off returns to it, and
    Add Event keeps the points already clicked, so you can pan to the next landmark mid-event.
    Choosing a mode by hand while panning ends the pause. **Middle mouse button:** hold it and drag
    to pan in any mode; on release you are back in what you were doing (pending Add Event points are
    kept). ◀ ▶ step half a
    window. **Thumbwheels** (IRIX style): the vertical wheel left of the plot zooms Y (pick the channel,
    or *all*, under it), the horizontal wheel below zooms X. Drag, or scroll over a wheel;
    double-click resets. **Toggle Side Panel** hides the event table to widen the plot.
- **Exports** available for each set:
  - legacy CSV/XLSX (identical columns to Tagger_GUI);
  - CSV with author columns;
  - one CSV per recording (ZIP);
  - NN `__predicted.xlsx` layout;
  - full edit history (who / when / before / after).

### Step 3: NN

Pick the set that holds the windows, an **algorithm** and a **checkpoint**. Each algorithm is one of
the developer's scripts, kept unchanged in `vendor/`:

| Algorithm | Script | Default checkpoint |
|---|---|---|
| **NN1** (the default) | `vendor/NeuralNetwork.py`: StrongOpt1D optical model, z-score edges and refinement | `best_opt_strict.pt` |
| **NN2** | `vendor/NeuralNetwork2.py`: optical and electrical CNNs with a guard layer | `best_opt_strict2.pt` |

The job runs the script's own functions on every window (NN1: `build_npz_for_row` and
`run_inference_on_npz`; NN2: `build_npz_for_row` and its `GuardedDetector`), reading each ABF once.
The result is a new annotation set named after what made it, for example
`NN2 · best_opt_strict2 · on Event CSVs · 2026-12-10 14:05 · oguz`. The set also records the script's
and the checkpoint's SHA-256, the checkpoint's file name, the source set, and who ran it when; the
Annotations tab shows the algorithm and checkpoint under the set's kind (point at it for the rest).
Sets made before 0.1.25 are shown as NN1.

**review_required (NN2).** NN2 checks its own answers and leaves out the landmarks of a channel it is
unsure about. NanoTag keeps those guesses as the event's landmarks, with NN2's own formulas for the
levels and features, and marks the event **review required** with NN2's note (for example "neural
optical uncertain"). These events:

- are listed in Quality control right after the red flags (**Show: review required**);
- are left out of clustering unless you tick **include review_required traps** (the job's log says
  how many);
- stop being review required when someone saves them in the QC editor. If the points are right as
  they are, the editor's Save button reads **Confirm** (<kbd>Enter</kbd>).

On the synthetic test recordings NN2 placed the short events (0.3–0.6 s) wrongly and marked them
review required, while the long ones (1–1.6 s) were right. NanoTag gives exactly what
`NeuralNetwork2.py`'s own `run_landmarks_on_npz` gives on the same windows, so check NN2 against
hand-tagged events of your own before relying on it.

**Checkpoints** (🧠 **Models**). A checkpoint belongs to one algorithm: NanoTag reads which one from the
key names in the file (NN1: a `"model"` state_dict; NN2: `"optical"` and `"electrical"`), so the file
can have any name (`.pt` or `.pth`). Anything else is refused. Everyone can upload checkpoints and
delete the ones they uploaded; an admin picks each algorithm's default. From the command line:
`sudo nanotag-admin register-model /path/any_name.pth [--default]`.

### Step 3a: Fix on a whole set (rule-based landmarks)

The QC editor's Fix rules (`nanotag/fixer.py`, described in Step 3b) can also run on every event of a
set, from the **🔧 Fix** button on a set's row (Annotation sets page or Annotations tab), **🔧 Fix
traps…** on the Quality control page, or the **Fix: rule-based landmarks** card under the 🧠 Neural
network / Fix tab:

- **Guess windows** (0.1.40) is for recordings with no event windows: it finds the traps in every
  recording's optical signal and makes a set of their windows, with each trap's points guessed too if
  "and each trap's points" is ticked (the default). A trap is a sharp rise followed by a sharp fall,
  the level between them above the level on both sides; "sharp" is a change over 50 ms at least 3 times
  the typical 50 ms change of that recording (200 Hz, 25 ms running median). Pieces less than 0.4 s
  apart are one trap (a dip in a plateau); each window runs from 60 ms before the rise to 60 ms after
  the fall. On the 685 traps jake checked (BDS 027) it found about two in three, judged on the second of
  signal around each, so expect misses and some extra windows: correct them in QC. To measure it on a
  whole experiment that has windows, run Guess windows there (points unticked) and ⚖ Compare its set
  with the windows set: found / missed / extra per file.
- **Guess traps without NN** places every point from each event's window alone, as **Fix all** does.
  Start it from the set that holds the windows (for example the imported event CSVs).
- **Fix traps** moves the points you choose and keeps the others: *O2 only*, *O2 and E1–E4* (O1 and O3
  kept), *E1–E4* (O1–O3 kept), *O1–O3 from the window* (E1–E4 kept) or *all points from the window*.

Either way the result is a **new set**; the set you start from is not changed. It is named after what
was done, for example `Fix · fixed O2 · on NN best_opt_strict on Manual tags · 2026-12-10 23:30 · oguz`,
and records the Fix settings, the NanoTag version, the source set and who ran it when (point at
"Fix · …" under the set's kind). The values under moved points are read from the display signal as
in a QC edit. Events Fix can't place keep their points (Fix traps) or stay blank (Guess traps), with
the reason in their notes. A Fix set can be checked in QC, compared and clustered like any other set.
"Guess traps" sets use the NN formulas; "Fix traps" sets use the formulas of the set they start from.

**How Fix compares with the NNs (0.1.38).** Measured on the 685 events of
`2026_10_21 B3S6-D1 10fM Taysha BDS 027` that jake changed in QC (set 46), on the points he placed
himself (the ones he moved; on the others he kept NN1's, which flatters NN1). The rules were tuned on half
of the events; these numbers are from the other half. NN2 (set 44, the same windows) is a fair
comparison: jake saw neither its points nor Fix's. Share within 25 / 50 / 100 / 300 ms of jake:

| | O1 | O2 | O3 | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|---|---|
| NN2 (best_opt_strict2) | 38/55/69/88 | 3/6/16/48 | 44/66/72/89 | 1/3/6/41 | 23/30/43/69 | 10/25/37/75 | 2/5/11/56 |
| Fix 0.1.34 | 39/58/69/88 | 55/63/71/80 | 36/54/65/87 | 4/8/14/57 | 21/26/43/73 | 12/26/48/74 | 4/8/13/67 |
| Fix 0.1.36 | 47/58/72/90 | 56/64/71/81 | 52/69/78/92 | 3/5/10/51 | 37/41/48/75 | 16/35/52/82 | 6/9/11/67 |
| **Fix 0.1.38** | **47/58/72/90** | **56/64/71/81** | **52/69/78/92** | **12/23/33/71** | **37/41/48/75** | **29/38/56/78** | **12/17/47/78** |

NN1 can't be scored fairly here: these are exactly the points jake moved away from it. 0.1.38 changed
only the electrical points, after the lab's own review: E2 and E3 sit on the entry and exit spikes, E1
and E4 mark the electrical background 100–400 ms away from them (jake put E4 closer, so E4 agrees with
him less often than it might). Use **Guess traps without NN** on a window set and correct the guesses in QC: what you
move lands in its QC_corrected_ set and `nanotag-admin export-snippets <id> --modified-only` is the
feedback to tune the rules further.

### Step 3b: Quality control

Wrong landmarks give wrong features, and clustering then sorts on them, which can produce clusters
that aren't real. **🔍 Quality control** (in the experiment's sidebar, and next to each annotation set)
checks every event of a set before you cluster. It opens on the newest NN set.

**QC corrections go to their own set.** Quality control never changes the set it checks. The first QC
action on a set (a moved point, Suppress, Mark, Delete, Confirm, or an event counted as reviewed)
copies the set to **QC_corrected_*name*** and is applied there, and the page reopens on that set with
the same event open. From then on everyone who checks the set works on the same QC_corrected_ set:
Quality control on the set opens it, with a note at the top and a link to view the set itself
read-only. So you can cluster the original and the corrected set separately and compare them
(⚖ Compare → What changed in QC). Each corrected event remembers the event it came from, so Compare
and the run comparison pair them exactly. QC on a QC_corrected_ set changes it directly. A page that
was still showing the set when someone else started its corrections is told so and reopens on them;
nothing is applied twice. Renaming a set renames its QC_corrected_ set along; deleting a set leaves its
corrections as they are (marked "(deleted)"). The corrected set is a copy made at the first QC action:
later changes to the set itself (in the Tagger) don't reach it. A "Send to QC" from a run of the set
opens its corrections, ordered by that run.

**Sets checked before 0.1.28** were changed in place. The update to 0.1.28 splits each NN set that QC
or the Tagger changed: QC_corrected_*name* gets the set as it was (with the history of those changes,
so "modified by" still works there) and the set goes back to the algorithm's output (moved points put
back, deleted events back, events added later removed, QC state cleared; a `qc-split` entry in its
history). It runs once; `sudo nanotag-admin qc-split` shows what it did, `--run` splits again any NN
set still changed in place. Clustering runs made from a set after it was corrected in place still
point at that set: their reports and files are unchanged, but View in Tagger and Send to QC on such a
run now show the algorithm's landmarks. Cluster the QC_corrected_ set again for runs on the corrected
events.

- **The album** shows every event as a small picture of its three channels with its landmarks.
  - The suspicious ones come first, each with the reason under it.
  - **Red flags:** the entry spike (E1/E2) in the second half of the event's window, or the exit spike
    (E3/E4) in the first half.
  - **Warnings**, listed after the red flags: landmarks out of order (O1–O3 or E1–E4), an event not
    fully tagged. A landmark outside the window is not a flag.
  - **Show** filters by red flags, warnings, not reviewed, reviewed, suppressed or marked; **File**
    keeps one recording.
  - The line above the album counts reviewed, flagged, suppressed, marked and modified events.
  - **Modified in QC.** An event saved in the QC editor says **modified by** *name* at the top of its
    picture: the last person who saved it there. An **i** after the name means several people did;
    pointing at it lists them with dates. **Show: modified in QC** lists those events. **Original
    positions** (ticked by default) draws where the moved points were before, dashed. An event counts
    as modified while one of its points or window edges is away from where it was before its first QC
    save; edits made in the Tagger don't count. Edits made before 0.1.24 count whether they were made
    in QC or the Tagger, because NanoTag didn't tell them apart then.
  - **Pictures − / +** (or the <kbd>-</kbd> and <kbd>+</kbd> keys) makes the pictures smaller or larger,
    in five sizes; the browser remembers the choice.
  - **↻ Re-sort** sorts again after fixes.
- **The quick editor** opens when you click an event (or press Enter on it).
  - Drag any point (O1–O3, E1–E4) or a window edge with the mouse. The measures (duration, OSC,
    RefOSC, spikes) and the flags update as you drag. Drag elsewhere to pan, use the wheel to zoom,
    and double-click to see the whole event again.
  - **Time between points** (ticked by default): brackets like `|---- 310 ms ----|` between O1, O2
    and O3 at the bottom of the optical channel and between E1, E2, E3 and E4 at the bottom of the
    electrical channel, with O1→O3 and E1→E4 on a second row. Times under 1 s are in ms (one decimal
    under 10 ms), longer ones in s. A label that does not fit between its bars goes above them; a
    negative time (points out of order) is red. They follow the points as you drag.
  - A modified event shows **modified by** *name* in the editor's title bar, its original positions
    dashed ("O2 before"), and a **Changed in QC** table: each moved point, where it was, where it is,
    the difference and who moved it. Both checkboxes are remembered by the browser.
  - **Save** saves; it is greyed out while there is nothing to save. **◀ Previous** and **Next ▶**
    save first (untick "save on Previous / Next" to stop that) and count the event as reviewed.
  - The 10 events before and after the open one are fetched as soon as it opens, then up to 40 on
    each side, so Previous and Next are instant.
  - **Revert** puts the event back as it was when you opened it, even after a save. A saved revert is
    a new edit in the history.
  - **Fix optical** (<kbd>O</kbd>), **Fix O2** (<kbd>H</kbd>), **Fix electrical** (<kbd>E</kbd>) and
    **Fix all** (<kbd>F</kbd>) guess where the points go and move them there, as if you had dragged them: Save keeps them, Revert undoes
    them, nothing is saved until then. The message under the plot says which points moved and how big
    the spikes are. The guesses are made on the signal the editor shows, by fixed rules (`nanotag/fixer.py`;
    no neural network):
    - *Optical* (0.1.36). The trap is looked for inside the window, give or take 50 ms. Its edges are
      the outermost points where the signal (200 Hz, 25 ms running median) is 30 % of the way from the
      level before / after (20th percentile of the first / last twelfth) to the top (90th percentile):
      the first such point from the start, the last from the end, so a dip or a partial drop inside the
      trap is never taken for its end. **O1** is the foot of the rise: in the 30 ms before that point, the
      last one within noise (or 5 % of the step) of the lowest. **O3** is the bottom of the fall, however
      slowly it falls: the same in the 30 ms after the fall's point, the first one. **O1** is where the rise leaves the
      level before, **O3** where the fall has settled at the level after, and **O2** the highest point
      of the optical signal (5 ms running mean) between them. R1–R3 follow, as always.
    - *Fix O2* puts O2 at that highest point between O1 and O3 as they are now, and moves nothing else.
    - *Electrical.* **E2** is the most prominent upward peak from 50 ms before O1 to 200 ms after it:
      the entry spike (0.1.36; up to 0.1.35 the largest excursion either way from O1 to 150 ms after it).
      **E3** is the exit spike: the most prominent peak, up or down, from 100 ms before O3 to 250 ms after
      it, peaks near O3 preferred (0.1.38). **E1** and **E4** mark the electrical background: from 100 to
      400 ms before E2 / after E3 (outside the window if need be), the point of a 10 ms running mean
      closest to its median there (0.1.38), so entry spike = E2 − E1 and exit spike = E3 − E4 measure each
      spike from the background (up to 0.1.37 E3 was the largest excursion in the 40 ms before O3, and
      E1 / E4 sat right next to their spike). The message gives each spike in units of how much that median level wiggles: a range with no spike
      gives around 2–4, below 5 it is called weak.
    - Fix electrical uses O1 and O3 as they are now, so fix the optical points first; Fix all does both
      in that order.
    - 0.1.33 changed O2, E2 and E3 to where jake puts them in QC (685 corrected events exported with
      `nanotag-admin export-snippets`, section 3). Up to 0.1.32 O2 was where the rise reaches the plateau
      and E2/E3 were looked for ±100 ms around O1 and the start of the fall; those agreed with him on
      12–15 % of the points within 25 ms. Step 3a has the numbers for the new rules.
    - Checked on synthetic traps made to look like real ones (stepped rises, drifting plateaus, slow
      falls, a hump before some traps, an electrical level step during the trap, spikes of either sign
      after O1 and just before O3, some events without a spike), seen through the display's 100 Hz
      filter: median error under 3 ms for O1, 16 ms for O3 (the end of a slow fall sinks into the
      noise), under 1 ms for E2 and E3 where there is a spike. E3 is looked for in the 40 ms before O3,
      so where O3 is off by more than that, E3 is too.
  - **Suppress** leaves the event out of clustering. It stays in the set, the Tagger and the exports,
    and **Un-suppress** puts it back. Moving any of its points also un-suppresses it, here or in the
    Tagger.
  - **Mark** flags the event for a proper fix later, with the note typed beside it. **Show: marked**
    lists those events.
  - **Delete** asks for a second click. **Open in Tagger** opens the event in the Tagger, for fixes
    that need more context.
  - Every button has a key: <kbd>1</kbd>–<kbd>7</kbd> pick O1…E4, <kbd>8</kbd>/<kbd>9</kbd> the
    window edges, <kbd>,</kbd>/<kbd>.</kbd> move the picked point (<kbd>Shift</kbd> ×10),
    <kbd>Enter</kbd> save, <kbd>→</kbd> or <kbd>N</kbd> next, <kbd>←</kbd> or <kbd>P</kbd> previous,
    <kbd>Z</kbd> revert, <kbd>O</kbd> / <kbd>H</kbd> / <kbd>E</kbd> / <kbd>F</kbd> fix optical / O2 / electrical / all,
    <kbd>S</kbd> suppress, <kbd>M</kbd> mark, <kbd>Del</kbd> delete, <kbd>T</kbd> Tagger,
    <kbd>Esc</kbd> close.
- Saving goes through the same server code as the Tagger: the values under moved points are read from
  the same signal, someone else's newer change is refused ("changed by X"), and everything is in the
  set's edit history. On a locked set the QC view is read-only for non-admins.
- **In the Tagger,** suppressed events are hatched gray. **Show suppressed events** (display options,
  ticked by default) hides them from the plot. The events table gets a **suppressed** column once the
  set has a suppressed event, and **Suppress / un-suppress selected** (under the table) works on the
  selected event. Nothing else in the Tagger changed.
- The **📈 Reports** page has a **Suspicious** column: how many of each run's events QC flags now (with
  the number of red flags). The number opens QC on that run, showing the flagged events.
- **Send to QC** from a cluster report (Cluster median properties: one link for all clusters, one per
  cluster) opens the QC view on that run's events. After the flags, the events farthest from their
  cluster's median come first: the mean difference of their feature ranks from the cluster's median
  ranks, shown on each card. Use **Clustering run** at the top of the QC view to do the same from
  there.

### Step 4: Clustering

Pick one or more sets (sets from other experiments can be pooled too) and the same parameters as the
desktop app: α, Max K, bootstraps, duration limits, minimum cluster %, NA imputation and features.
This runs clustering.py's engine. Suppressed events (quality control) are left out; the job's log says
how many.

**Conditions.** Tick DC, AC, AOM … to cluster only those recordings; tick "one run per ticked
condition" to get a separate run (and report) for each.

A run started by mistake can be stopped: **⏹ Stop** on its row (Clustering results or the Jobs tab).

Outputs:

- the interactive **HTML report**, with the **experiment's name** in large type under its title and
  the sample name under it (both also in the PDF and in Download HTML). Everything below is shared:
  everyone who opens the report from NanoTag sees the same names and colors.
  - **Data source**, the first section of the Report tab: the annotation set(s) the run clustered,
    with what made each (algorithm and checkpoint, imported, QC corrections of …, clone of …) and its
    number of events in the run; the conditions clustered when the run was limited to some; and the
    ABF files with their condition and number of events (and set, when the run pooled several). The
    numbers come from the run's own labels, so they add up to the report's events. Its **Show** box
    (ticked by default, remembered by the browser) hides the section; unticked, it is also left out of
    Save as PDF and Download HTML, for reports going to customers (set names made by the neural
    network include who ran it). The experiment's name stays in both. The run's ZIP keeps the section.
  - **Names.** In the K Breakdown table (and in the Explore other K table), the small ✎ next to a
    cluster gives it a friendly name, shown in parentheses — `C0 (Full)`, `C1 (Partial 1)` (Enter
    saves, Esc cancels, an empty name removes it). **✎²** sets a second line, shown under it. A name can
    have up to 4 lines of 60 characters: typing `\n` in the ✎ box starts a new line (`Full\nNarrow band`
    sets both lines at once). The names appear in the report's tables, in its plots (K Selection pie,
    Feature Relationships, both 3D legends, the per-K pies) and therefore in **Save as PDF**. Names
    belong to one K column: C0 at K=3 is not the same cluster as C0 at K=4.
  - **Colors.** **🎨 Reassign colors** (above the K Breakdown table for the report's K, next to
    "Preview K" for any other K) picks each cluster's color from a palette or any color, or resets them.
    Colors also belong to one K. They are used in the tables (a dot), both 3D plots, the K Selection and
    per-K pies, Feature Relationships and the Sankey plot, whose colors start at the report's K and follow
    each cluster's lineage to the other K values.
  - **Explore other K** has the same tools as the Report tab: X/Y/Z axis choices and point details
    (file, row, features) in its 3D plot, the ✎ names and the colors. **📄 Full report at K = n** opens
    the whole report — K Selection, Sankey, K Breakdown, figures, 3D Explorer, Save as PDF — drawn at
    that K instead of the recommended one, with its own **ZIP** and **labels CSV** (also linked on the
    run's row). It is made the first time it is opened (a few seconds) and kept with the run. It says
    "Chosen K" everywhere and names the K the bootstrap LRT recommended; the run itself, its labels and
    its recommended report are not changed.
  - **The event behind a point.** Beside both 3D plots a panel shows the event under the mouse: the
    signal around it on the Optical, OpticalRe and electrical channels with its landmarks (O1–O3,
    R1–R3, E1–E4), its file, row and the feature values that were clustered. **Live preview** (top of
    the panel, ticked by default) means the panel follows the mouse. Clicking a point unticks it and keeps
    that event (drawn as a ring); **◀ ▶** then step through the events of its cluster. Ticking Live
    preview again, or Esc, goes back to following the mouse. The line under each plot says how.
    **Show graph** (ticked by default) turns the preview off: then hovering does nothing and a click
    shows the details without the graph. While it is on, the previews of all the run's events are
    downloaded in the background when the report opens (a few MB for a large run, made once on the
    server and kept by the browser), so hovering is instant; editing or deleting one of the run's events
    makes them again. A rotation that starts on a point does not keep it; only a click does. **Show radar** adds a radar plot of every feature of the event,
    as its rank among all events of the run (centre lowest, edge highest), with the cluster's median
    ranks dashed for comparison (its legend names the cluster, with its color). Tooltips show the point's values on the three axes chosen. If the event
    was edited or deleted after the run, the panel says so. Both settings are remembered by the browser.
    **Show histograms** (under the radar, off by default, remembered too) draws one histogram per
    clustered feature (duration, OSC, entry and exit spike, …) with a "% of events" axis. It follows
    **Live preview**: while the mouse is on a point, that event's cluster in the cluster's color over the
    shape of all events (grey), with the event marked by a black line; off the points, all the run's
    events; a clicked (kept) event's cluster stays until you press Esc or tick Live preview again.
    Each feature has 48 bins over the 1st–99th percentile of the run's values; values beyond go in the
    end bins (a marked event beyond them says so). They work in Explore other K and in Download HTML too.
  - **Feature histograms** (after Cluster median properties, at the end of the Report tab at the report's
    K and of Explore other K at the K chosen there): a row for all events, then one per cluster, each
    with a histogram per feature (340 × 170 px, 0.1.38), the same bins and axis, the cluster over all
    events in grey. Its
    **Show** box (ticked by default, remembered by the browser) hides the section; unticked, it is also
    left out of Save as PDF and of Download HTML. In the PDF the histograms are two per line and a row
    is never split across pages.
  - **Save as PDF keeps the colors** (cluster dots, the K Breakdown's recommended and lowest-BIC
    columns, histogram bars) even with the print dialog's "Background graphics" unticked, and long
    sections (Cluster median properties, Feature histograms) flow from page to page between their cards
    and rows instead of leaving blank pages before them (0.1.39).
  - **View in Tagger** opens the **cluster view** in a new tab: the Tagger with all files of the event's
    experiment, centred on that event, every event banded in its cluster's color (gray: not clustered),
    the cluster legend, a cluster column in the events table, **Show events of** to keep one cluster
    (◀ Prev / Next event ▶ then step through that cluster), **‹ ›** to go to the previous / next event
    of the selected event's cluster in any file (with "event 12 of 369 in C1" between them) and **Show
    cluster annotations** to turn the bands off. Navigation is the Tagger's (thumbwheels, Pan, middle button, zoom buttons); the editing
    controls are greyed out and nothing can be saved from it. **✏ Switch to editing view** opens the
    selected event in the normal Tagger; **↩ Go to cluster report** goes back to the report (and K) you
    came from. While more than 200 events are in view (zoomed out over several files) the cluster view
    leaves out the landmark markers (O1–O3, R1–R3, E1–E4) and says so under the plot; they come back when
    you zoom in. Drawing thousands of markers was what made zooming and panning slow. The cluster view uses the Tagger's own code, and the editing Tagger is unchanged
    (`tests/tagger_fingerprint.py` compares it with an earlier release, page, callbacks and drawings).
  - **Cluster median properties** (at the end of the Report tab, at the report's K, and at the end of
    Explore other K, at the K chosen there). One radar shows every cluster's median ranks together, in
    the cluster colors. Then a card per cluster: its median radar (the median rank of each feature among
    all events of the run), a table of its median feature values in their units, and its **most typical
    event** with its signal and landmarks: the event whose ranks are closest to the cluster's median
    ranks (events edited or deleted after the run are passed over). The **Show** box next to the title
    (ticked by default, remembered by the browser) hides the section; unticked, it is also left out of
    Save as PDF and of Download HTML. In the PDF a card is never split across pages. **Show all events**
    (next to Show, off by default) adds a second radar to each card with every event of the cluster as a
    thin line and the median dashed, for quality control: an event far from the bundle is an outlier
    worth a look. Unticking it puts the cards back as they were.
  - **⬇ Download HTML** (next to Save as PDF) saves the report as **one HTML file** to send to people
    without a NanoTag account. It opens from disk in any recent browser (Chrome, Edge, Firefox, Safari
    from 2023 on) with no server: the cluster names and colors, the figures, both 3D plots with their
    axis choices, Explore other K at every K, and the event panel (signal preview, radar, ◀ ▶) all work.
    It includes Cluster median properties at every K, unless that section's Show box is unticked.
    It leaves out what needs the server or is for the lab only: the ✎ pencils, Reassign colors, View in
    Tagger, links to other reports and downloads; no user names are in it. ABF file names and event
    numbers stay. The file is drawn at the K of the report it was downloaded from (a chosen-K report
    gives a chosen-K file). Size: about 5 MB for plotly.js plus about 1.3 kB per event (8 MB for 1,300
    events); above 30 MB of previews they are left out and the panel says so. The same file is in the
    run's ZIP and in the chosen-K ZIP. A browser's own "Save page as" does not work for this (the page
    loads its data from the server).
  - Nothing is clustered again for any of this. The plots are redrawn from the run's saved files when
    the report is opened, with clustering.py's own figure functions (in the K Selection figure only the
    pie is redrawn, the BIC curve is kept from the original picture). The clusters at the other K values
    are saved by every run made with 0.1.16 or later; for older runs they are recovered once, by fitting
    the GMM sweep again with the run's own seeds, and used only if they reproduce the run's clusters
    exactly. The downloaded files of the run are unchanged;
- a ZIP with every file the desktop "Save Results" writes, plus the one-file HTML report (the report
  page's cached previews are not put in the ZIP);
- a labels CSV that maps each event to its cluster.

### Step 5: Compare outputs

**⚖ Compare** (main menu, and **⚖ Compare outputs** in an experiment's sidebar) compares annotation sets
or clustering runs. It changes nothing.

**Annotation sets.** Pick a **reference** (for example the hand-tagged set) and up to six sets to compare
with it (NN1, NN2, other checkpoints, other people's tags). Sets from other experiments can be listed
too ("list sets of other experiments too"). **What changed in QC** under a set that has QC corrections
compares the set with its QC_corrected_ set: what the checkers moved, by how much, and what they
deleted. A set with QC edits of its own (a QC_corrected_ set, or a set edited in place before 0.1.28)
also appears as **"(before QC edits)"**: the set with every point and value put back where it was
before its first QC edit and the events deleted after QC started brought back.

- Events are matched to the reference events of the same ABF file (by file name, so a set in another
  experiment works) by the overlap of their windows, or of O1–O3 when an event has no window: at least
  20 % overlap (intersection over union), best pairs first, one to one.
- A line per set: how many reference events it found, how many it missed, how many it has that the
  reference doesn't, and its review-required and suppressed counts.
- **Per landmark**, the set minus the reference: the share of reference points it has too, the median
  and 90th percentile of the absolute difference, the median difference (positive = later), the share
  within 5, 10 and 20 ms, how many moved by more than 0.5 ms, and a histogram of the differences (bins
  at ±0.5, 2, 5, 10, 20 and 50 ms; point at a bar for its count).
- **Per feature** (duration, OSC, RefOSC, entry and exit spike): the median difference and the median
  absolute difference, each set with its own formulas.
- **The events**, those that differ most first: not found, then a point only one side has, then the
  largest difference. Clicking one (or <kbd>↑</kbd> <kbd>↓</kbd>) draws it: optical, opt-ref and
  electrical in three panels one above the other, with every set's points in its own color (reference
  black and solid, the others dashed, each point labelled), and a table of each set's times with the
  difference from the reference, its measures and its status. Wheel zooms, drag pans, double-click
  shows the whole event again.
- **⬇ CSV**: one row per reference event, with each set's time per landmark and its difference from
  the reference.
- The address keeps the choice, so a comparison can be bookmarked or sent to a colleague.
- **📄 Save as PDF** (next to ⬇ CSV, once there are results) opens the browser's print dialog on a
  print layout (A4 landscape): the selections, the summary, the tables per point and feature with
  their histograms, the selected event (plot and table side by side) and the list of events (pick
  first 50, first 200, all or none beside the button). Choose **Save as PDF** as the printer.

**Clustering runs.** Pick run A and run B and a K for each (the recommended K first; any K the run
kept). Their events are paired: the same event when both clustered the same set, otherwise matched by
file and window as above (an NN1 run against an NN2 run on the same windows works).

- How many events are in both runs and in only one.
- **Adjusted Rand index** of the paired events (1 = the same grouping, 0 = no better than chance), and
  the share of paired events in **corresponding clusters**, each cluster of A paired with one of B so
  that as many events as possible agree.
- **A cross table**: paired events per cluster of A (rows) and of B (columns), shaded by the share of
  the row, the corresponding pairs ringed, plus the events only one run has. Clicking a cell lists its
  events; when the two runs clustered different sets, **Compare their landmarks** opens the annotation
  comparison of just those events.
- **A Sankey diagram** of the paired events from A's clusters to B's, in the reports' cluster colors
  and names.
- **Cluster medians** of both runs side by side (the values of Cluster median properties).
- **📄 Save as PDF** (next to Compare) prints the agreement, the cross table, the cell you listed, the
  Sankey diagram and the medians.

Both PDFs keep every color of the tables (cross-table shades, cluster and set color chips, red "not
found" text, histograms) even when the print dialog's "Background graphics" box is unticked. The PDF
file name is taken from what is compared.

The cluster reports themselves are not changed.

### Bundles

**Experiment bundle** exports an experiment with its annotation sets and edit history, optionally
including the ABFs. **Import bundle** on the Experiments page recreates it on any NanoTag server.

### Stopping jobs

Queued jobs can be **cancelled** and running ones **stopped** (⏹ Stop on the ⏱ Jobs page, the
experiment's Jobs tab, the job's log page, or a clustering run's row). A running job's process and
everything it started are ended within a few seconds and half-done results are removed: a stopped
clustering run is marked *cancelled* without outputs, a stopped NN or Fix job leaves no partial set, a stopped
ingest keeps the previous display data (or asks for Re-ingest). Files already copied by an import job
stay. Only the person who started a job, or an admin, can stop it.

### Permissions

All users can see and edit everything. An admin can:

- **lock** an annotation set, making it read-only for non-admins;
- **restrict** an experiment to named users.

---

## 3. Administration

| Task | Command |
|---|---|
| Add user / admin | `sudo nanotag-admin add-user alice` · `sudo nanotag-admin add-user bob --admin` |
| Reset password | `sudo nanotag-admin passwd alice` (or on the web Admin page) |
| Promote / demote | `sudo nanotag-admin set-role alice admin` |
| Disable / enable | `sudo nanotag-admin disable alice` |
| List users | `sudo nanotag-admin list-users` |
| Register a checkpoint | `sudo nanotag-admin register-model /path/model.pt [--default]` (NN1 or NN2, read from the file; `--default` makes it its algorithm's default) |
| Backup now | `sudo nanotag-admin backup` (runs nightly at 02:30; kept 30 days in `/srv/nanotag/backups`) |
| Allow a data folder | `sudo /opt/nanotag/current/deploy/add-import-root.sh /home/oguz/NanoporeTagging` |
| Import a folder (terminal) | `sudo nanotag-admin import-folder DIR [--dry-run] [--all] [--mode copy]` |
| Export everything (move server) | Admin page → **📦 Export data and configuration**, or `sudo nanotag-admin export-site [--with-zarr] [--with-abf]` |
| Import from another server | `sudo ./deploy/migrate-from.sh you@oldserver [--with-abf]` or `sudo ./deploy/migrate-from.sh bundle.tar` |
| Self-check | `sudo nanotag-admin check` |
| Signal snippets for tuning Fix | `sudo nanotag-admin export-snippets SET [--n 300] [--modified-only] [--no-fix]` — SET is the set's id or exact name. Saves, for each event (a random `--n`, 0 = all), the optical, opt-ref and electrical signal Fix reads around it (2 kHz, int16), its points and QC state, the points of the event it was copied from (for a QC_corrected_ set: the original, so the moved points show) and Fix all's guess, in `<data>/exports/snippets-….zip` (about 30–60 kB per event). It prints the `cp` command to get it into your home folder |
| QC corrections split (0.1.28) | `sudo nanotag-admin qc-split` (what the update split) · `--run` (split NN sets still changed in place) |
| Tagger problems | `sudo journalctl -u nanotag-web --since "1 hour ago" \| grep -E "browser\|tagger:"` — the Tagger page sends its browser errors to this log, and a page that keeps reloading itself is reported there |
| Logs | `journalctl -u nanotag-web -f` · `journalctl -u nanotag-worker -f` |
| Restart | `sudo systemctl restart nanotag-web nanotag-worker` |
| Settings | `/etc/nanotag/nanotag.env` (port, parallel jobs `NANOTAG_WORKERS`, import folders), then restart |

**Disk.** Each experiment needs about 1.02× its ABF size: 16 × 1.8 GB ABF plus about 0.6 GB of
Zarr. With 3.3 TB free that is roughly 100 experiments. The Admin page shows the free space.

**What to back up:**

- `/srv/nanotag/db`, the annotations (nightly copies are kept in `/srv/nanotag/backups`);
- `/srv/nanotag/abf`, the raw data.

The Zarr store can always be rebuilt with **Re-ingest**.

### Moving NanoTag to another machine

Everything people made on a server — **user accounts** (with their passwords), experiments,
recordings, annotation sets, events and their edit history, NN models, clustering runs and outputs,
and the server settings — goes into one *site bundle* (`.tar`).

1. Install NanoTag on the new machine (`sudo ./deploy/install.sh ...`, as in section 1).
2. Either let the new server fetch everything over SSH (resumable; best when ABFs come along):

   ```bash
   # on the NEW server, from the release folder
   sudo ./deploy/migrate-from.sh oguz@ANIServer               # data + settings + display data
   sudo ./deploy/migrate-from.sh oguz@ANIServer --with-abf    # ... and the ABF files
   ```

   You type your sudo password on the old server once (it writes the bundle). Bundle, display data
   and ABFs are copied with rsync into a staging folder; if the copy is interrupted, run the same
   command again and it resumes. Your SSH user must be in the old server's `nanotag` group (the
   installer adds the installing user) and the old server must run 0.1.11 or later.

   Or download the bundle from **Admin → 📦 Export data and configuration** (tick *display data* and,
   if wanted, *ABF files*), copy it over, and run `sudo ./deploy/migrate-from.sh nanotag-site-….tar`.

3. The script stops NanoTag on the new server, backs up its database, installs the bundle, rewrites
   file paths for the new machine and starts NanoTag again. Users sign in with their old passwords.

Details:

- The new server keeps its own secret key, port and firewall rule. `--apply-config` also copies the
  old worker/thread/display settings; all old settings are saved in `<data>/imported-config-*.env`.
- Without display data, recordings whose ABF is there are re-ingested automatically; recordings with
  neither are marked *missing* (import their ABFs again — the annotations are kept).
- ABFs that were **used in place** (e.g. under `/home/oguz/NanoporeTagging`) keep their path if the
  same folder exists on the new machine (copy it there and allow it with `add-import-root.sh`);
  otherwise, with `--with-abf`, they are copied into NanoTag's ABF store. `--map OLD=NEW` rewrites a
  path prefix if the folder lives elsewhere now.
- A server that already has experiments or extra users is only replaced with `--force`. Jobs that
  were queued or running on the old server are not carried over. The old server is not changed.
- To merge single experiments into a server that is already in use, use experiment bundles instead.

---

## 4. Updates

```bash
tar xzf nanotag-0.2.0.tar.gz && cd nanotag-0.2.0
sudo ./deploy/update.sh                 # or: sudo ./deploy/update.sh ~/nanotag-0.2.0.tar.gz
sudo ./deploy/update.sh --wait 30       # first wait up to 30 min for running jobs to finish
sudo ./deploy/update.sh --import-root /home/oguz/NanoporeTagging   # also allow a data folder
sudo /opt/nanotag/current/deploy/update.sh --rollback   # go back to the previous release
```

The updater does the following:

1. Backs up the database.
2. Installs the new code as a new release folder and updates the Python packages.
3. Switches `/opt/nanotag/current` and migrates the database.
4. Restarts the services and checks that NanoTag itself, with the new version, answers on the port,
   rolling back automatically if not. If another program (for example a `python Tagger_GUI.py` left
   running) holds the port, it stops before changing anything and names that program.
5. Keeps the last 5 releases.

**Using your own versions of the scripts.** The server runs *unmodified* copies of `NeuralNetwork.py`
(NN1), `NeuralNetwork2.py` (NN2) and `clustering.py` from `vendor/`. To use your own edited versions
of `NeuralNetwork.py` (NN1) and `clustering.py`:

```bash
sudo ./deploy/update.sh --scripts-dir ~/NanoporeTagging
```

They are remembered and carried over in later updates.

---

## 5. Known issues / recommendations parked for later

The filter logic is deliberately **unchanged** from the originals. These are the points noted during
the design review, kept here for a later decision.

1. **Tagger display filter delay.** `Tagger_GUI.py` shows a *causal* 8-pole Bessel (`sosfilt`) at
   100 Hz, which delays edges by roughly 10 ms. The NN path uses zero-phase `filtfilt`. Hand-placed
   and NN landmarks are therefore measured on differently delayed signals. A zero-phase display
   filter would remove the offset; switching is a one-line change in `nanotag/ingest.py` plus a
   re-ingest.
2. `NeuralNetwork.py` names its window filter `BESSEL_ORDER`, but `design_sos` builds a
   **Butterworth** filter.
3. **Sign conventions differ between the scripts:**
   - OSC is signed in the Tagger export but absolute in the NN output.
   - Spikes are signed in both, but clustering takes |peak − base|.

   NanoTag keeps each set's own convention: Tagger formulas for manual/imported sets, NN formulas for
   NN sets, and values from the source file when a file provides them.
4. In the web Tagger, amplitudes at clicked or dragged landmarks are read from the stored 10 kHz
   filtered signal. The desktop tool interpolated the full-rate filtered signal. The difference is
   negligible at a 100 Hz bandwidth.
5. Not yet in the web version: the clustering GUI's interactive Point Inspector (manual exclusions),
   and folder comparison. The HTML report's interactive 3D view and "Explore other K" tab are
   included, clusters can be given friendly names and colors, and a full report can be made at any K.
6. The editing Tagger with **Show all files of the experiment** ticked is slow on large experiments
   (about 5 s per zoom or pan with 1,300 events over 12 files), for the same reason the cluster view was:
   every event's landmark markers are drawn. 0.1.19 fixed this in the cluster view only; the editing
   Tagger was left unchanged on purpose. The same limit can be applied there if wanted.

## Uninstall

```bash
sudo systemctl disable --now nanotag-web nanotag-worker nanotag-backup.timer
sudo rm -f /etc/systemd/system/nanotag-* /usr/local/bin/nanotag-admin
sudo rm -rf /opt/nanotag /etc/nanotag           # code + config
# data (ABFs, annotations): /srv/nanotag — delete only if you are sure
```

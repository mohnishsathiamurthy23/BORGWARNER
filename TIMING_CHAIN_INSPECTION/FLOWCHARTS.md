# How the timing-chain inspection demo works

The diagrams describe the local synthetic demo. The proposed production interfaces are shown as future steps; this repository does not yet control a camera or PLC.

## 1. Project flow, one link at a time

```mermaid
flowchart LR
    A[Create synthetic link and true dimensions] --> B[Render paired top and side images]
    B --> C[Show link entering conveyor]
    C --> D[Load both images at scan zone]
    D --> E{Usable images?}
    E -- No --> NG[NG bin and reason]
    E -- Yes --> F[Measure ten dimensions]
    F --> G{All measurements available?}
    G -- No --> NG
    G -- Yes --> H[Compare with demo recipe limits]
    H --> I{Optional visual CNN loaded?}
    I -- Yes --> J[Crop regions and score visible defects]
    I -- No --> K[Local decision gate]
    J --> K
    K --> L{All required checks pass?}
    L -- Yes --> OK[OK bin]
    L -- No --> NG
    OK --> M[Show values and update counters]
    NG --> M
    M --> N{More links?}
    N -- Yes --> C
    N -- No --> O[Demo complete]
```

The browser calls `/api/next` only when a link reaches the scan zone. Python runs `inspect_link` on the two PNG images and returns the measured values, decision, and reasons. The browser then animates the link to its bin. The `expected_decision` in the manifest is for checking the generated fixture; it is not used to make the live decision.

## 2. TwinView MicroGauge custom architecture

```mermaid
flowchart TB
    subgraph Capture[Paired views]
      T[Top camera image]
      S[Side camera image]
    end
    subgraph Geometry[Full-resolution geometry path]
      T --> TC[Plate and bore edge and circle fits]
      S --> SC[Plate and bush edge fits]
      TC --> TM[Pitch, left and right concentricity, skew]
      SC --> SM[Gap, four extrusions, tilt]
      TM --> D[Dimension vector and quality flags]
      SM --> D
    end
    subgraph Visual[Small optional visual path]
      T --> R[Configured 128x128 grayscale crops]
      S --> R
      R --> DW[Depthwise separable CNN: 8,109 parameters]
      CT[Crop position one-hot] --> HD[Shared 64-unit head]
      DW --> HD
      HD --> VS[Five defect scores per crop]
      VS --> AG[Maximum score per defect]
    end
    D --> G[Deterministic local decision gate]
    AG --> G
    P[Recipe limits, thresholds, calibration and health] --> G
    G --> OK[GOOD / OK]
    G --> NG[NOT_GOOD / NG]
    G --> LOG[Local dimension and reason record]
    LOG -. Connected option only .-> CLOUD[Queued HTTPS upload]
```

`run_demo.py` also creates toy visual-defect crops with obvious overlays and trains the CNN for a software walkthrough. The displayed links are accepted or rejected primarily by the measured dimensions; the CNN scores are shown as a separate synthetic demonstration. Real defect images and metrology are still needed to evaluate the visual path and set production limits.

# 2-Level, 6-Neuron ANN (ExOR / ExNOR) in Logisim

A neural network that computes **ExOR** and **ExNOR** of two inputs, built entirely from logic gates, adders and multiplexers in Logisim. It uses a piece-wise linear **PLAN approximation of tanh** and a hand-built **radix-8 Booth multiplier with a carry-save adder (CSA) tree**, all in 16-bit fixed point **FXP(6,10)**.

![Top-level ANN interface in Logisim](docs/images/final_architecture_compressed.png)

> Course project, CSE526 (Group 04) by Abdulwahab Shaikh (AU2440099) and Priyam Modi (AU2440030).

## Highlights

| | |
|---|---|
| **Network** | X1, X2 → 4 hidden neurons (Y1–Y4) → Y5 = ExOR (from Y1, Y2), Y6 = ExNOR (from Y3, Y4) |
| **Number format** | FXP(6,10): 16-bit two's complement, 1 sign + 5 integer + 10 fractional bits, 1.0 = `0x0400` |
| **Neuron** | `Z = X1·W1 + X2·W2 + Wb`, `Y = PLAN(Z)` |
| **Multiplier** | Radix-8 Booth (digits −4…+4), 7 partial-product rows, 5 CSA32 cells in 4 levels, one 32-bit final adder |
| **Activation** | PLAN tanh, 10 sections, 9 comparators + priority encoder + three 16:1 mux tables, max error vs tanh 0.044 |
| **Output bits** | `ExOR_Bit = (Y5 ≥ 0.5)`, `ExNOR_Bit = (Y6 ≥ 0.5)` |
| **Verified** | 8815 test cycles, hardware output bit-exact with the Python model, 100 % classification |

## Circuit screenshots

**1. Top-level interface.** Two 16-bit inputs (X1, X2) go in, and the FXP outputs Y5/Y6 plus the ExOR and ExNOR bits come out.

![Top-level interface](docs/images/final_architecture_compressed.png)

**2. Network layers (`ANN_main`).** Four hidden neurons (Y1–Y4) feed two output neurons: Y5 = ExOR from (Y1, Y2) and Y6 = ExNOR from (Y3, Y4). Weights are 16-bit constants, and each output bit is a comparator against `0x0200` (0.5).

![Network layers](docs/images/multilevel_ann.png)

**3. Single neuron (`Neuron`).** Two FXP multipliers and two adders compute `Z = X1·W1 + X2·W2 + Wb`, then PLAN tanh gives `Y`.

![Single neuron](docs/images/single_neuron.png)

**4. PLAN tanh (`PLAN_tanh`).** Nine comparators and a priority encoder pick one of 10 sections. Three 16:1 multiplexers supply `xi`, `yi` and `mi`, and the output is `Y = yi + mi·(X − xi)`.

![PLAN tanh implementation](docs/images/plan_tanh.png)

The plot below shows PLAN (red) against true tanh (blue); the maximum error is 0.044.

![tanh vs PLAN approximation](docs/images/tanh_vs_plan.jpeg)

## Requirements

- **Logisim 2.7.15** for `circuits/final/` (the main, fully verified design)
- **Logisim-evolution 4.0.0** for `circuits/logisim-evolution/` and `circuits/standalone-multipliers/`
- Python 3 (standard library only) for the test-vector tool

The files were made in different Logisim versions and may not open correctly in the other one, so use the version listed for each.

## Quick start

1. Clone the repo:
   ```bash
   git clone https://github.com/<your-username>/logisim-ann-exor-exnor.git
   ```
2. Open `circuits/final/ANN_Booth_CSA_Logisim-2.7.15.circ` in Logisim 2.7.15.
3. Open the **ANN_Testbench** circuit (it holds the ROM, 16-bit counter and clock).
4. Raise the simulation limit if needed (Simulate → Options → Simulation Limit; the project used 500000 because the combinational logic is deep).
5. Enable the clock (Simulate → Ticks Enabled, or Ctrl+K) and watch `X1_Mon`, `X2_Mon`, `Y5_FXP`, `Y6_FXP`, `ExOR_Bit`, `ExNOR_Bit`.

To use your own test inputs, generate a ROM image and load it into the testbench ROM (right-click ROM → Load Image):

```bash
python scripts/ann_tool.py generate     # writes data.txt (ROM image, X2:X1 per 32-bit word)
```

## Verifying the circuit against the Python model

Log the testbench probes to a file from Logisim (Simulate → Logging, or Chronogram export) and check it:

```bash
python scripts/ann_tool.py check testbench/output.txt --data testbench/data.txt
python scripts/ann_tool.py selftest     # sanity-test the checker without Logisim
```

`ann_tool.py` contains a bit-accurate model of the circuit (multiplier, PLAN table, wrap-around adders), so the comparison is exact, not approximate.

## Circuit hierarchy (`circuits/final/`)

```
ANN_Testbench ── ROM (2^16 × 32) + counter + clock
└── ANN_main ── 6 × Neuron, weights as 16-bit constants, output comparators
    └── Neuron ── 2 × FXP_Mult, 2 adders, PLAN_tanh
        ├── FXP_Mult
        │   ├── MULT_MULTIPLES   A, 2A, 3A, 4A
        │   ├── BOOTH_Q          splits B into bits
        │   ├── BOOTH_DIGIT_0…5  each = BOOTH_ENCODE + PP_SELECT
        │   ├── CSA32 / CSA_TREE 7 → 5 → 4 → 3 → 2 rows
        │   └── FINAL_ADDER      32-bit add, >> 10, keep bits 25…10
        └── PLAN_tanh            comparators, priority encoder, xi/yi/mi mux tables
```

## Weights

Trained in MATLAB, stored in hardware as `round(value × 1024)`. Full table with hex codes is in the [report](docs/report.pdf); the raw values are in [`matlab/`](matlab/PLAN_tanh_lookup_and_weights.txt).

| Neuron | Inputs | W1 | W2 | Wb |
|---|---|---|---|---|
| N1 (Y1) | X1, X2 | -0.92243 | 0.92290 | 0.80811 |
| N2 (Y2) | X1, X2 | -1.19710 | 1.19760 | -0.82135 |
| N3 (Y3) | X1, X2 | 14.70480 | 14.60430 | -4.16030 |
| N4 (Y4) | X1, X2 | 12.97450 | 12.90270 | -22.08290 |
| N5 (Y5) | Y1, Y2 | -7.96640 | 6.24530 | 9.54450 |
| N6 (Y6) | Y3, Y4 | -3.64920 | 4.70690 | 8.35610 |

## Results

| Check | Result |
|---|---|
| Hardware vs bit-accurate model | Y5 and Y6 identical in 8815 / 8815 rows (0 LSB difference) |
| Classification | ExOR 100 %, ExNOR 100 % (0 false positives, 0 false negatives) |
| Margin to 0.5 threshold | Y5: logic 1 ≥ 0.9990, logic 0 ≤ 0.2910. Y6: logic 1 ≥ 0.9990, logic 0 ≤ 0.0020 |
| PLAN vs tanh | max error 0.044 |

## Repository layout

```
circuits/
  final/                  main design (Logisim 2.7.15), radix-8 Booth + CSA
  logisim-evolution/      port to Logisim-evolution 4.0.0
  standalone-multipliers/ Baugh-Wooley, Booth and CSA multipliers with demo circuits
  archive/                earlier iterations, kept for history
testbench/                data.txt (ROM image) and output.txt (logged outputs)
scripts/                  ann_tool.py: generate inputs, check outputs, bit-accurate model
matlab/                   PLAN table and trained weights
docs/                     full report (PDF and DOCX), images
```

## Known limitations

- Adders wrap on overflow (no saturation), so inputs above about 1.09 are not supported.
- The (0,1) input corner is not present in the captured log `output.txt`; add it to the ROM for a complete test.
- Y5 at (0,0) and (1,1) is about 0.28 instead of the ideal 0. This comes from PLAN error amplified by the large layer-2 weights, and it stays 0.209 below the threshold, so the output bits remain correct.
- Weights are fixed; there is no on-chip training.

## License

MIT, see [LICENSE](LICENSE).
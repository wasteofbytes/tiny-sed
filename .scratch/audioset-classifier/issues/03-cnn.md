# Resolve missing CNN architecture details

Type: research
Status: resolved

## Question

Which layers and parameter counts are specified, and what implementation choices reproduce the total?

## Answer

[The supplied summary, p. 1, “Proposed model” and “Network”](../../../Multi-Label-Audio-Classification-Summary.pdf#page=1) specifies **16,946 trainable parameters**. One shared CNN processes nine overlapping two-second windows. It uses five convolutions with 8, 16, 24, 32 and 32 filters, batch normalization, ReLU, temporal averages and peaks, 25% dropout and ten independent sigmoid outputs. “Training” specifies classwise linear softmax pooling across windows before the loss.

The PDF leaves kernels, biases, strides, padding and frequency reduction open. One matching design starts with a single log-mel channel, reduces frequency to one value per channel and time step, then concatenates temporal means and maxima. The following counts are derived from those choices.

| Trainable component | Calculation | Count |
| --- | --- | ---: |
| Bias-free convolutions, kernels in time × frequency order | 1×8×3×3 + 8×16×3×4 + 16×24×3×3 + 24×32×3×3 + 32×32×2×2 | 16,072 |
| Batch normalization scale and offset | 2 × (8 + 16 + 24 + 32 + 32) | 224 |
| Dense weights and biases | (2 × 32) × 10 + 10 | 650 |
| **Total** | 16,072 + 224 + 650 | **16,946** |

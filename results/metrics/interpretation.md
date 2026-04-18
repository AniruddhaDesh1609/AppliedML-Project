### Interpretation Based on This Run

- The best final test accuracy came from **ResNet-style CNN**.
- Moving from the shallow plain model to the deeper plain model changed final test accuracy by **+0.0236**.
- Replacing the deep plain architecture with a depth-matched residual network changed final test accuracy by **+0.0234**.
- The residual network improved best validation accuracy over the deep plain model by **+0.0166**.
- Epoch to reach 0.70 validation accuracy: shallow = **5**, deep plain = **6**, residual = **4**.
- Average first-parameter gradient norm over the last three epochs: deep plain = **0.3900**, residual = **0.3625**.

The experiment answers the depth question directly. If the deeper plain network does not clearly outperform the shallow baseline, then depth alone is not enough. The deep plain model adds representational capacity, but optimization can still become harder.

The residual comparison isolates the shortcut effect. The deep plain and residual models share a closely matched stage structure, so a better residual result suggests that shortcut connections are helping optimization rather than simply benefiting from a different scale of capacity.

The gradient norm curves add another perspective. If the deep plain network shows weaker early-layer gradients or noisier optimization than the residual model, that supports the degradation story from the original paper: the deeper plain network is harder to train effectively, while residual connections preserve a more reliable path for gradient flow.

This is still a student-scale reproduction. CIFAR-10 has much smaller images and fewer classes than ImageNet, the models are shallower than the largest ResNets in the paper, and the training budget is modest. Even so, the central question is the same: does depth alone help, or do shortcut connections make deeper models practical? This notebook tests that idea directly with local evidence.

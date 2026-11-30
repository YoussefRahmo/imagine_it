"""SSVEP decoders: CCA, FBCCA, TRCA, FBTRCA, Riemannian, CSP+LDA and EEGNet.

Every model follows the same tiny interface, so the benchmark can treat them
identically::

    model.fit(X_train, y_train)      # X shaped (trials, channels, samples)
    predictions = model.predict(X_test)

CCA and FBCCA need no calibration data (``fit`` does nothing). The other models
learn from the calibration trials passed to ``fit``.

To add a new model, write a class with ``fit``/``predict`` and add one entry to
``MODEL_BUILDERS`` at the bottom of this file.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Protocol

import numpy as np
from scipy.linalg import eigh

from .config import Config
from .signal_utils import bandpass, filter_bank_bands


class Decoder(Protocol):
    """Interface every model implements."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Decoder":
        """Learn from calibration trials X (trials, channels, samples) and labels y."""
        ...

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the predicted class index for every trial in X."""
        ...


def _fb_weights(n_bands: int, a: float = 1.25, b: float = 0.25) -> np.ndarray:
    """Standard FBCCA/FBTRCA sub-band weights: higher bands count less."""
    # The exponent downweights higher-frequency bands while b keeps their weight nonzero.
    return np.array([k ** (-a) + b for k in range(1, n_bands + 1)])


# =========================================================================== CCA / FBCCA
def _orthonormal_basis(A: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the (mean-centered) columns of A, via QR."""
    A = A - A.mean(0, keepdims=True)
    # QR removes redundant directions so later correlations use independent components.
    q, _ = np.linalg.qr(A)
    return q


class CCAClassifier:
    """Canonical correlation analysis against sine/cosine reference signals.

    For each target frequency we build references (sin and cos of the
    fundamental and its harmonics) and measure how strongly the EEG correlates
    with them. The target with the highest correlation wins.

    ``n_bands=1`` is plain CCA; ``n_bands>1`` is FBCCA (CCA per sub-band,
    combined with decreasing weights).
    """

    def __init__(self, freqs: np.ndarray, fs: float, n_harm: int = 3, n_bands: int = 1):
        """Set up the references; ``n_bands`` > 1 turns plain CCA into FBCCA."""
        self.freqs = np.asarray(freqs)
        self.fs = fs
        self.n_harm = n_harm
        self.bands = filter_bank_bands(self.freqs, fs, n_bands) if n_bands > 1 else None
        self.weights = _fb_weights(len(self.bands) if self.bands else 1)
        self._reference_cache: Dict[int, List[np.ndarray]] = {}

    def _references(self, n_samples: int) -> List[np.ndarray]:
        """Orthonormal reference bases for every target (cached per window length)."""
        if n_samples not in self._reference_cache:
            # Build time coordinates once per window length and reuse them across trials.
            t = np.arange(n_samples) / self.fs
            bases = []
            for f in self.freqs:
                # Sine/cosine pairs at the fundamental and harmonics encode each target frequency.
                ref = np.stack(
                    [fn(2 * np.pi * h * f * t)
                     for h in range(1, self.n_harm + 1) for fn in (np.sin, np.cos)],
                    axis=1,
                )
                bases.append(_orthonormal_basis(ref))
            self._reference_cache[n_samples] = bases
        return self._reference_cache[n_samples]

    def _max_correlations(self, X: np.ndarray) -> np.ndarray:
        """Largest canonical correlation of each trial with each target: (trials, targets)."""
        refs = self._references(X.shape[-1])
        corr = np.zeros((len(X), len(refs)))
        for i, trial in enumerate(X):
            q_eeg = _orthonormal_basis(trial.T)  # (samples, channels)
            for c, q_ref in enumerate(refs):
                # The leading singular value is the largest canonical correlation between bases.
                corr[i, c] = np.linalg.svd(q_eeg.T @ q_ref, compute_uv=False)[0]
        return corr

    def scores(self, X: np.ndarray) -> np.ndarray:
        """Score of every target for every trial: (trials, targets); higher means more likely."""
        if self.bands is None:  # plain CCA: one broad band
            lo, hi = max(3.0, np.min(self.freqs) - 1), 0.45 * self.fs
            return self._max_correlations(bandpass(X, self.fs, lo, hi))
        return sum(w * self._max_correlations(bandpass(X, self.fs, lo, hi)) ** 2
                   for w, (lo, hi) in zip(self.weights, self.bands))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CCAClassifier":
        """CCA needs no calibration data, so this does nothing."""
        return self  # training-free

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Pick the target with the highest score for each trial."""
        return self.scores(X).argmax(1)


# =========================================================================== TRCA / FBTRCA
def _trca_filter(Xc: np.ndarray) -> np.ndarray:
    """Spatial filter that makes the trials of ONE class as reproducible as possible.

    Xc is (trials, channels, samples). Solves the generalized eigenproblem
    S w = lambda Q w and returns the eigenvector with the largest eigenvalue.
    """
    Xc = Xc - Xc.mean(-1, keepdims=True)
    Q = np.einsum("tcs,tds->cd", Xc, Xc)   # channel covariance within trials
    total = Xc.sum(0)
    S = total @ total.T - Q                # covariance BETWEEN different trials
    Q = Q + 1e-6 * np.trace(Q) / Q.shape[0] * np.eye(Q.shape[0])  # regularize
    _, vecs = eigh(S, Q)
    return vecs[:, -1]


def _flatten_and_normalize(A: np.ndarray) -> np.ndarray:
    """Flatten each item to a vector, remove its mean and scale to unit length."""
    A = A.reshape(A.shape[0], -1)
    A = A - A.mean(1, keepdims=True)
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)


class TRCAClassifier:
    """Ensemble TRCA: one spatial filter per class, all filters stacked, then
    template matching. ``n_bands>1`` gives the filter-bank version (FBTRCA).
    """

    def __init__(self, freqs: np.ndarray, fs: float, n_bands: int = 1):
        """Choose the sub-bands (one band for TRCA, several for FBTRCA) and their weights."""
        self.freqs = np.asarray(freqs)
        self.fs = fs
        if n_bands > 1:
            self.bands = filter_bank_bands(self.freqs, fs, n_bands)
        else:
            self.bands = [(max(3.0, np.min(self.freqs) - 1), 0.45 * fs)]
        self.weights = _fb_weights(len(self.bands))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TRCAClassifier":
        """Learn one spatial filter and one template per class, in every sub-band."""
        self.classes_ = np.unique(y)
        self._filters, self._templates = [], []
        for lo, hi in self.bands:
            Xb = bandpass(X, self.fs, lo, hi)
            W = np.stack([_trca_filter(Xb[y == c]) for c in self.classes_], axis=1)  # (channels, K)
            templates = np.stack([Xb[y == c].mean(0) for c in self.classes_])        # (K, channels, samples)
            templates = templates - templates.mean(-1, keepdims=True)
            # Project every class template through every class filter.
            projected = np.einsum("ck,pcs->pks", W, templates)
            self._filters.append(W)
            self._templates.append(_flatten_and_normalize(projected))
        return self

    def scores(self, X: np.ndarray) -> np.ndarray:
        """Weighted template-matching score of every class for every trial."""
        total = 0
        for w, (lo, hi), W, templates in zip(self.weights, self.bands, self._filters, self._templates):
            Xb = bandpass(X, self.fs, lo, hi)
            Xb = Xb - Xb.mean(-1, keepdims=True)
            projected = _flatten_and_normalize(np.einsum("ck,ncs->nks", W, Xb))
            total = total + w * (projected @ templates.T) ** 2
        return total

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Pick the class with the highest template-matching score."""
        return self.classes_[self.scores(X).argmax(1)]


# =========================================================================== Riemannian
class FBRiemannClassifier:
    """Narrow band around each stimulus frequency -> covariance matrix ->
    tangent space -> logistic regression."""

    def __init__(self, freqs: np.ndarray, fs: float, half_width: float = 0.75, C: float = 1.0):
        """Store the band half-width (Hz) and the logistic-regression strength ``C``."""
        self.freqs = np.asarray(freqs)
        self.fs = fs
        self.half_width = half_width
        self.C = C

    def _covariances(self, X: np.ndarray) -> List[np.ndarray]:
        """One covariance matrix per trial for each stimulus frequency's narrow band."""
        from pyriemann.estimation import Covariances  # lazy: optional dependency

        return [
            # Each target is filtered separately so its covariance emphasizes that frequency.
            Covariances("oas").fit_transform(
                bandpass(X, self.fs, max(1.0, f - self.half_width), f + self.half_width, order=3)
            )
            for f in self.freqs
        ]

    def _features(self, covs: List[np.ndarray]) -> np.ndarray:
        """Map covariances to the tangent space and join all bands into one feature matrix."""
        # Concatenate per-frequency tangent features so the classifier sees every target band.
        return np.hstack([ts.transform(c) for ts, c in zip(self._tangent_spaces, covs)])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FBRiemannClassifier":
        """Fit the tangent spaces, scale the features and train logistic regression."""
        from pyriemann.tangentspace import TangentSpace
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        covs = self._covariances(X)
        self._tangent_spaces = [TangentSpace().fit(c) for c in covs]
        features = self._features(covs)
        self._scaler = StandardScaler().fit(features)
        self._clf = LogisticRegression(C=self.C, max_iter=3000).fit(self._scaler.transform(features), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the class of each trial with the trained logistic regression."""
        features = self._features(self._covariances(X))
        return self._clf.predict(self._scaler.transform(features))


# =========================================================================== CSP + LDA
class CSPLDAClassifier:
    """Common spatial patterns (CSP) followed by linear discriminant analysis (LDA).

    CSP is a classic motor-imagery method; here it is adapted to SSVEP. For every
    target frequency f we band-pass the EEG narrowly around f and learn, one-vs-rest,
    spatial filters that maximise the power of trials where the user looked at that
    target relative to all other trials. The log-power of the filtered signals, over
    all targets, forms the feature vector, which LDA (with automatic shrinkage, so it
    works with few calibration trials) classifies. Needs calibration data.
    """

    def __init__(self, freqs: np.ndarray, fs: float, half_width: float = 1.0, n_pairs: int = 1):
        """Store settings; ``n_pairs`` filters are kept from EACH end of the CSP spectrum."""
        self.freqs = np.asarray(freqs)
        self.fs = fs
        self.half_width = half_width
        self.n_pairs = n_pairs

    def _band(self, X: np.ndarray, c: int) -> np.ndarray:
        """Band-pass X narrowly around the stimulus frequency of class index ``c``."""
        f = self.freqs[c]
        return bandpass(X, self.fs, max(1.0, f - self.half_width), f + self.half_width, order=3)

    @staticmethod
    def _mean_covariance(X: np.ndarray) -> np.ndarray:
        """Average of the trace-normalised spatial covariance of each trial: (channels, channels)."""
        covs = np.einsum("tcs,tds->tcd", X, X)
        covs /= np.trace(covs, axis1=1, axis2=2)[:, None, None]  # remove overall amplitude
        return covs.mean(0)

    def _csp_filters(self, Xb: np.ndarray, is_target: np.ndarray) -> np.ndarray:
        """CSP spatial filters separating target trials from the rest: (channels, 2 * pairs).

        Solves the generalized eigenproblem C_target w = lambda (C_target + C_rest) w.
        Eigenvectors with the largest eigenvalues keep the target's power high; those
        with the smallest keep the rest's power high. We keep both extremes.
        """
        c_target = self._mean_covariance(Xb[is_target])
        total = c_target + self._mean_covariance(Xb[~is_target])
        total += 1e-6 * np.trace(total) / total.shape[0] * np.eye(total.shape[0])  # regularize
        _, vecs = eigh(c_target, total)  # eigenvalues come out in ascending order
        k = max(1, min(self.n_pairs, vecs.shape[1] // 2))
        return np.hstack([vecs[:, -k:], vecs[:, :k]])

    def _features(self, X: np.ndarray) -> np.ndarray:
        """Log-power of each target's CSP-filtered narrow band: (trials, features)."""
        feats = []
        for c, W in zip(self.classes_, self._filters):
            projected = np.einsum("ck,ncs->nks", W, self._band(X, c))
            feats.append(np.log(projected.var(-1) + 1e-12))
        return np.hstack(feats)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CSPLDAClassifier":
        """Learn one CSP filter set per target, then train LDA on the resulting features."""
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # lazy import

        self.classes_ = np.unique(y)
        self._filters = [self._csp_filters(self._band(X, c), y == c) for c in self.classes_]
        self._lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        self._lda.fit(self._features(X), y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Classify each trial with LDA on its CSP log-power features."""
        return self._lda.predict(self._features(X))


# =========================================================================== EEGNet
class EEGNetClassifier:
    """Compact CNN (EEGNet) trained on the calibration trials.

    PyTorch is imported lazily, so the other models work without it. Expect
    EEGNet to trail the classical models on small per-subject calibration sets.
    """

    def __init__(self, n_classes: int, fs: float, epochs: int = 60, lr: float = 3e-3,
                 batch_size: int = 32, F1: int = 8, D: int = 2, F2: int = 16,
                 dropout: float = 0.5, seed: int = 0):
        """Store the network size and training settings (nothing is trained yet)."""
        self.n_classes, self.fs, self.epochs, self.lr, self.batch_size = n_classes, fs, epochs, lr, batch_size
        self.F1, self.D, self.F2, self.dropout, self.seed = F1, D, F2, dropout, seed

    def _build_network(self, n_channels: int, n_samples: int):
        """Build the EEGNet PyTorch module for the given channel and sample counts."""
        import torch
        import torch.nn as nn

        temporal_kernel = max(3, int(self.fs // 2)) | 1  # force an odd kernel size
        F1, D, F2, p, n_out = self.F1, self.D, self.F2, self.dropout, self.n_classes

        class Net(nn.Module):
            def __init__(self):
                """Create the two convolution blocks and the final linear classifier."""
                super().__init__()
                # Block 1: temporal filters, then a spatial filter per temporal filter.
                self.block1 = nn.Sequential(
                    nn.Conv2d(1, F1, (1, temporal_kernel), padding=(0, temporal_kernel // 2), bias=False),
                    nn.BatchNorm2d(F1),
                    nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),
                    nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(p))
                # Block 2: separable convolution to combine the temporal features.
                self.block2 = nn.Sequential(
                    nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False),
                    nn.Conv2d(F1 * D, F2, 1, bias=False),
                    nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(p))
                with torch.no_grad():  # find the flattened feature size with a dummy pass
                    n_features = self.block2(self.block1(torch.zeros(1, 1, n_channels, n_samples))).numel()
                self.classifier = nn.Linear(n_features, n_out)

            def forward(self, x):
                """Run a batch (n, 1, channels, samples) through both blocks and return class scores."""
                return self.classifier(self.block2(self.block1(x)).flatten(1))

        return Net()

    @staticmethod
    def _prepare(X: np.ndarray) -> np.ndarray:
        """Normalize every channel of every trial; add a singleton 'image' axis."""
        X = X - X.mean(-1, keepdims=True)
        return (X / (X.std(-1, keepdims=True) + 1e-8)).astype(np.float32)[:, None]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EEGNetClassifier":
        """Train the network with Adam on the calibration trials."""
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        # Convert normalized EEG arrays into the tensor shapes and label dtype expected by PyTorch.
        inputs = torch.tensor(self._prepare(X))
        targets = torch.tensor(y, dtype=torch.long)
        self._net = self._build_network(X.shape[1], X.shape[2]).to(self._device)
        optimizer = torch.optim.Adam(self._net.parameters(), lr=self.lr, weight_decay=1e-3)
        loss_fn = nn.CrossEntropyLoss()

        for _ in range(self.epochs):
            self._net.train()
            # Shuffle each epoch so mini-batches do not preserve class or recording order.
            order = torch.randperm(len(inputs))
            for start in range(0, len(inputs), self.batch_size):
                batch = order[start:start + self.batch_size]
                if len(batch) < 2:  # BatchNorm needs at least 2 samples
                    continue
                optimizer.zero_grad()
                loss = loss_fn(self._net(inputs[batch].to(self._device)), targets[batch].to(self._device))
                # Backpropagate the batch loss and update the network parameters.
                loss.backward()
                optimizer.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the class of each trial in batches, without computing gradients."""
        import torch

        self._net.eval()
        inputs = torch.tensor(self._prepare(X))
        outputs = []
        # Disable gradient tracking and batch predictions to bound inference memory use.
        with torch.no_grad():
            for start in range(0, len(inputs), 128):
                logits = self._net(inputs[start:start + 128].to(self._device))
                outputs.append(logits.argmax(1).cpu().numpy())
        return np.concatenate(outputs)


# =========================================================================== registry
# A builder takes (freqs, fs, n_classes, cfg) and returns a fresh, untrained model.
ModelBuilder = Callable[[np.ndarray, float, int, Config], Decoder]

def _build_cca(freqs: np.ndarray, fs: float, n_classes: int, cfg: Config) -> Decoder:
    """Plain CCA (no filter bank)."""
    return CCAClassifier(freqs, fs, n_bands=1)


def _build_fbcca(freqs: np.ndarray, fs: float, n_classes: int, cfg: Config) -> Decoder:
    """Filter-bank CCA with 4 sub-bands."""
    return CCAClassifier(freqs, fs, n_bands=4)


def _build_trca(freqs: np.ndarray, fs: float, n_classes: int, cfg: Config) -> Decoder:
    """Ensemble TRCA (single band)."""
    return TRCAClassifier(freqs, fs, n_bands=1)


def _build_fbtrca(freqs: np.ndarray, fs: float, n_classes: int, cfg: Config) -> Decoder:
    """Filter-bank TRCA with 4 sub-bands."""
    return TRCAClassifier(freqs, fs, n_bands=4)


def _build_riemann(freqs: np.ndarray, fs: float, n_classes: int, cfg: Config) -> Decoder:
    """Narrow-band Riemannian tangent-space classifier."""
    return FBRiemannClassifier(freqs, fs)


def _build_csp_lda(freqs: np.ndarray, fs: float, n_classes: int, cfg: Config) -> Decoder:
    """CSP spatial filters + LDA."""
    return CSPLDAClassifier(freqs, fs)


def _build_eegnet(freqs: np.ndarray, fs: float, n_classes: int, cfg: Config) -> Decoder:
    """EEGNet CNN; epochs and seed come from the config."""
    return EEGNetClassifier(n_classes, fs, epochs=cfg.eegnet_epochs, seed=cfg.seed)


# model name -> builder. Add a new model here (one line) after writing its class.
MODEL_BUILDERS: Dict[str, ModelBuilder] = {
    "CCA": _build_cca,
    "FBCCA": _build_fbcca,
    "TRCA": _build_trca,
    "FBTRCA": _build_fbtrca,
    "Riemann": _build_riemann,
    "CSP_LDA": _build_csp_lda,
    "EEGNet": _build_eegnet,
}


def make_model(name: str, freqs: np.ndarray, fs: float, n_classes: int, cfg: Config) -> Decoder:
    """Create a fresh untrained model by name."""
    if name not in MODEL_BUILDERS:
        raise ValueError(f"unknown model '{name}'. Available: {sorted(MODEL_BUILDERS)}")
    # Builders keep model-specific constructor details out of the benchmark loop.
    return MODEL_BUILDERS[name](freqs, fs, n_classes, cfg)

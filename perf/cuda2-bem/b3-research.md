# B3 algorithm research and bounded prototype interpretation

Read Cheng et al., *A wideband fast multipole method for the Helmholtz equation in
three dimensions*, JCP216(2006)300–325, §§3–6, especially Fig1 and §4.1/§6.
[Primary paper](https://amath.colorado.edu/faculty/martinss/2014_CBMS/Refs/2006_rokhlin_wideband.pdf).
Their low-frequency h/j partial-wave representations and high-frequency diagonal
signatures require explicit, conditioned conversions. The transition depends on
requested precision and Hankel scaling. Low-frequency translations use a separate
exponential expansion machinery; high-frequency level transfers include spherical
resampling. A per-pair order cap is insufficient to implement this algorithm.

Inference for Sonium: retaining the existing geometric3 and k-distance2 guards
is necessary while investigating new representations. No unvalidated conversion
or relaxed guard is introduced. The bounded low-frequency prototype instead
compresses already accurate direct panel blocks with complete-pivot UV^T factors,
checks the entire block residual, retains dense fallback, and measures full
represented-operator change. It is neither nested nor a complete wideband FMM;
its dense construction peak and independent physical validation remain barriers.

Read Börm, *Directional H2-matrix compression for high-frequency problems*,
[primary preprint](https://arxiv.org/abs/1510.07087).
Directional H2 uses phase/direction-dependent local bases and hierarchical basis
relations. This differs from deleting directions from an existing full-sphere
quadrature. Existing cone pruning remains experimental pending rotation/cone and
independent operator/field evidence; a smaller active set is not an accuracy proof.

The pair-partition study is a separate correctness issue. Exact constant-panel
near-plus-far combinatorial coverage detects both omissions and duplicate ancestor
translations before numerical approximation error is considered. The old separated
640/kD10 case covers half its pairs twice. Unique highest-far partition removes
those duplicates but its remaining action error is still above1e-3. The old
1280/kD1/leaf4 tree omits569624pairs; complete partition restores roundoff parity.
Neither finding justifies an automatic performance policy change.

import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Field.ZMod
import Mathlib.Algebra.Group.Subgroup.Basic
import Mathlib.Analysis.Analytic.IsolatedZeros
import Mathlib.Analysis.Calculus.Deriv.Basic
import Mathlib.Analysis.Complex.CauchyIntegral
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Complex
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Data.Finset.Basic
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Int.Interval
import Mathlib.Data.ZMod.Basic
import Mathlib.FieldTheory.Galois.Basic
import Mathlib.LinearAlgebra.Determinant
import Mathlib.LinearAlgebra.FiniteDimensional.Defs
import Mathlib.LinearAlgebra.Matrix.GeneralLinearGroup.Defs
import Mathlib.LinearAlgebra.Matrix.Notation
import Mathlib.LinearAlgebra.Matrix.SpecialLinearGroup
import Mathlib.NumberTheory.NumberField.Basic
import Mathlib.NumberTheory.NumberField.DedekindZeta
import Mathlib.NumberTheory.Real.Irrational
import Mathlib.RepresentationTheory.Basic
import Mathlib.RepresentationTheory.Invariants
import Mathlib.RingTheory.DedekindDomain.Ideal.Lemmas
import Mathlib.RingTheory.Frobenius
import Mathlib.RingTheory.Ideal.Norm.AbsNorm
import Mathlib.Topology.Algebra.InfiniteSum.Basic
import Mathlib.Topology.Algebra.InfiniteSum.Defs
import Mathlib.Topology.Algebra.InfiniteSum.Order

open scoped BigOperators MatrixGroups NumberField

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace ResearchProofs.Projects.AlpogeCorollaries

/-!
# Formal Specifications for Corollaries Ü-1 to Ü-4 of Alpöge's 41 Statements
(`ResearchProofs.Projects.AlpogeCorollaries.Spec`, Revision v5)

Frozen specification contract for Pipeline 6 (`.RESEARCH/.LEAN`, Lean `v4.36.0` + Mathlib `v4.36.0`)
accompanying Package 3 (`DRAFT__Alpoge_41_Automorphic_BSD_KAM_Corollaries`), incorporating all
cross-provider review refinements (`gpt-6.2-sol` Rounds 1–4, Scope Contract `Ü-1A*`–`Ü-4A*` in
`LEAN_BLUEPRINT_ALPOGE_COROLLARIES_2026-12-08.md`, Revision v5):

1. `alpoge_cor1_artin_grh_and_no_siegel_zero` (`Corollary Ü-1A*` — Global Artin-GRH, `Re(s) = 1`
   Zero-Freeness, and Exclusion of Real Landau–Siegel Zeros from `AlpogeERHStatement` +
   `AlpogeArtinHolomorphyStatement` on Actual Galois Extensions of Number Fields):
   - Uses Alpöge's **verbatim** `AlpogeERHStatement` (`ExtendedRiemannHypothesis.Statement`) on
     Mathlib's `NumberField.dedekindZeta F s` and Alpöge's **verbatim**
     `AlpogeArtinHolomorphyStatement` (`ArtinHolomorphy.Statement`, including
     `alpogeInertiaInvariants`, `alpogeIsFrobeniusAt`, `alpogeIsEulerFactor`);
   - Couples each entire continuation `f i : ℂ → ℂ` individually to its Galois representation
     `ρ i : Representation ℂ (L ≃ₐ[K] L) (V i)` via a family of local Euler factors `P i v`
     (`alpogeIsEulerFactor (ρ i) v (P i v)`) and its Euler product `HasProd` on `1 < s.re`
     (proving global uniqueness on `ℂ` for any given Euler-factor family `P`, so equal-degree
     factors cannot be twisted by `e^s / e^{-s}`), proves via the Identity Theorem on `ℂ` that
     every `f i` satisfies full Artin-GRH on `0 < s.re`, non-vanishing on `s.re = 1`, and complete
     exclusion of real Landau–Siegel zeros on `(1 / 2, 1]`, and exhibits an explicit non-vacuous
     degree-2 witness with genuine critical-line zeros at `1 / 2 ± I`.

2. `alpoge_cor2_serre_padic_frattini_step_mod_psq` (`Corollary Ü-2B*` — Serre's Full Mod-`pⁿ`
   Frattini Lifting Tower for All `n ≥ 1`, Profinite System Closure, and `GL₂(ℤ/pⁿℤ)` Derived
   Determinant-Fiber Upgrade for Primes `p ≥ 5`):
   - Establishes the exact `𝔰𝔩₂(𝔽_p) ≅ ker(SL₂(ℤ/p²ℤ) → SL₂(𝔽_p))` Lie-kernel isomorphism and
     explicit commutator/`p`-th-power generation at `n = 2`;
   - Extends by induction to **all prime-power levels `n ≥ 1`**: every subgroup
     `H ≤ SL₂(ℤ/pⁿℤ)` whose mod-`p` reduction is `SL₂(𝔽_p)` satisfies `H = ⊤` (plus compatible
     projective-limit closure across all levels `n ≥ 1`);
   - Proves via derived-subgroup commutators (`[SL₂(𝔽_p), SL₂(𝔽_p)] = SL₂(𝔽_p)`) the full
     **`GL₂(ℤ/pⁿℤ)` determinant-fiber upgrade**: every subgroup `H̃ ≤ GL₂(ℤ/pⁿℤ)` whose mod-`p`
     image contains `SL₂(𝔽_p)` automatically contains `SL₂(ℤ/pⁿℤ)` and equals the full preimage of
     its determinant group `det(H̃) ≤ (ℤ/pⁿℤ)ˣ` (hence `H̃ = ⊤` whenever `det` is surjective).

3. `alpoge_cor3_explicit_kam_small_divisor_step` (`Corollary Ü-3*` — Constructive Threshold-to-`γ`
   Bridge, Trigonometric KAM Small-Divisor Bound, Complex-Strip Holomorphic Fourier Solution of the
   Cohomological Equation, and Quadratic Algebraic Witness `√2` for `d ≥ 1`):
   - Proves constructively that for any `d ≥ 1`, any `ℚ`-linearly independent frequency vector
     `(1, α₁, …, α_d)` satisfying a large-norm Subspace/Roth threshold
     `B < intSupNorm k → ‖k‖_∞^{-τ} ≤ |k₀ + k · α|` satisfies
     `0 < explicitDiophantineGamma α τ B` and
     `EffectiveDiophantineDatum d α (explicitDiophantineGamma α τ B) τ`;
   - Proves the trigonometric small-divisor lower bound `4 * γ * ‖k‖_∞^{-τ} ≤ ‖exp(2πi(k·α)) - 1‖`,
     coordinate-wise complex differentiability and the exact cohomological difference equation
     `u(z + α) - u(z) = v(z)` for `fourierTrigPoly` on all `z ∈ ℂ^d`, the uniform supremum-norm
     Cauchy estimate on `complexAnalyticStrip d ((σ - δ) / (2 * π * d))`, finite/UV-remainder/infinite
     `∑'` bounds, and the unconditional irrational witness `α = (√2)` (`d = 1`, `γ = 1 / 4`,
     `τ = 1 + 1 / (n + 1)`).

4. `alpoge_cor4_goursat_sl2_product_surjectivity` (`Corollary Ü-4A*` — Field Transvection Generation,
   Projective Simplicity, Non-Projective-Graph Dichotomy, `m`-Factor Ribet–Goursat Product Lift to
   `SL₂(ℤ/pⁿℤ)^m` & Equal-Determinant `GL₂(ℤ/pⁿℤ)^m` for `m ≥ 1, n ≥ 1`, and Explicit Diagonal `Δ₅`):
   - Proves `sl2ElemSubgroup F = ⊤` over every field `F` and projective simplicity of `SL₂(𝔽_p)`
     (`p ≥ 5`);
   - Proves Goursat's projective-graph dichotomy (`¬ IsProjectiveSL2Graph G → G = ⊤`), extends via
     Ribet's commutator induction to **arbitrary `m`-fold products** `Fin m → SL₂(ℤ/pⁿℤ)` for all
     `1 ≤ m, 1 ≤ n`, proves the equal-determinant fiber-product theorem on `Fin m → GL₂(ℤ/pⁿℤ)`
     for all `1 ≤ m, 1 ≤ n`, and proves sharpness directly on `sl2DiagonalSubgroup (ZMod 5)`.
-/

-- ============================================================================
-- Section 1: Definitions for Corollary Ü-1A* (Artin-GRH & NumberField Bridge)
-- ============================================================================

/-- Verbatim statement of Alpöge's `ExtendedRiemannHypothesis.Statement` (`ExtendedRiemannHypothesis.lean:8-12`)
using Mathlib's `NumberField.dedekindZeta`. -/
def AlpogeERHStatement : Prop :=
  ∀ (F : Type) [Field F] [NumberField F],
    ∃ Z : ℂ → ℂ, Differentiable ℂ Z ∧
      (∀ s : ℂ, 1 < s.re → Z s = (s - 1) * NumberField.dedekindZeta F s) ∧
      (∀ s : ℂ, 0 < s.re → Z s = 0 → s.re = 1 / 2)

/-- Verbatim inertia-invariants submodule `ArtinHolomorphy.ArtinLSeries.inertiaInvariants`
(`ArtinHolomorphy.lean:27-29`). -/
noncomputable def alpogeInertiaInvariants {K L : Type} [Field K] [NumberField K] [Field L] [NumberField L]
    [Algebra K L] {V : Type} [AddCommGroup V] [Module ℂ V]
    (ρ : Representation ℂ (L ≃ₐ[K] L) V) (Q : Ideal (𝓞 L)) : Submodule ℂ V :=
  Representation.invariants (ρ.comp (Q.inertia (L ≃ₐ[K] L)).subtype)

/-- Verbatim Frobenius predicate `ArtinHolomorphy.ArtinLSeries.IsFrobeniusAt`
(`ArtinHolomorphy.lean:31-32`). -/
def alpogeIsFrobeniusAt {K L : Type} [Field K] [NumberField K] [Field L] [NumberField L]
    [Algebra K L] (v : IsDedekindDomain.HeightOneSpectrum (𝓞 K))
    (σ : L ≃ₐ[K] L) (Q : Ideal (𝓞 L)) : Prop :=
  ∀ x : 𝓞 L, σ • x - x ^ Nat.card (𝓞 K ⧸ v.asIdeal) ∈ Q

/-- Verbatim local Artin Euler-factor predicate `ArtinHolomorphy.ArtinLSeries.IsEulerFactor`
(`ArtinHolomorphy.lean:34-40`). -/
def alpogeIsEulerFactor {K L : Type} [Field K] [NumberField K] [Field L] [NumberField L]
    [Algebra K L] {V : Type} [AddCommGroup V] [Module ℂ V]
    (ρ : Representation ℂ (L ≃ₐ[K] L) V)
    (v : IsDedekindDomain.HeightOneSpectrum (𝓞 K)) (P : ℂ → ℂ) : Prop :=
  ∃ Q : Ideal (𝓞 L), Q.IsPrime ∧ Q.comap (algebraMap (𝓞 K) (𝓞 L)) = v.asIdeal ∧
    ∃ σ : L ≃ₐ[K] L, alpogeIsFrobeniusAt v σ Q ∧
      ∃ A : Module.End ℂ (alpogeInertiaInvariants ρ Q),
        (∀ x : alpogeInertiaInvariants ρ Q, (A x : V) = ρ σ x) ∧
        ∀ z : ℂ, P z = LinearMap.det (1 - z • A)

/-- Verbatim statement of Alpöge's `ArtinHolomorphy.Statement` (`ArtinHolomorphy.lean:42-52`). -/
def AlpogeArtinHolomorphyStatement : Prop :=
  ∀ (K L : Type) [Field K] [NumberField K] [Field L] [NumberField L] [Algebra K L]
    [IsGalois K L] (V : Type) [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
    (ρ : Representation ℂ (L ≃ₐ[K] L) V), Nontrivial V →
    (∀ W : Submodule ℂ V, (∀ g, ∀ x ∈ W, ρ g x ∈ W) → W = ⊥ ∨ W = ⊤) →
    (∃ g, ρ g ≠ 1) →
    (∀ v : IsDedekindDomain.HeightOneSpectrum (𝓞 K), ∃ P : ℂ → ℂ, alpogeIsEulerFactor ρ v P) ∧
    ∀ P : IsDedekindDomain.HeightOneSpectrum (𝓞 K) → ℂ → ℂ, (∀ v, alpogeIsEulerFactor ρ v (P v)) →
      ∃ f : ℂ → ℂ, Differentiable ℂ f ∧ ∀ s : ℂ, 1 < s.re →
        HasProd (fun v => (P v ((Ideal.absNorm v.asIdeal : ℂ) ^ (-s)))⁻¹) (f s)

/-- Minimal analytic Artin factorization datum on `ℂ` (with no extraneous duality hypotheses):
entire functions `Z_K, Z_L` and `L ρ` (`ρ ∈ Irr`, `1 ≤ deg ρ`) satisfying the Artin factorization on
the Euler-product half-plane `1 < Re(s)` and `ERH` zero localization for `Z_L` on `0 < Re(s)`. -/
structure ArtinLFactorizationDatum (ι : Type) [DecidableEq ι] where
  Irr : Finset ι
  deg : ι → ℕ
  Z_K : ℂ → ℂ
  Z_L : ℂ → ℂ
  L : ι → ℂ → ℂ
  deg_pos : ∀ ρ ∈ Irr, 1 ≤ deg ρ
  diff_Z_K : Differentiable ℂ Z_K
  diff_Z_L : Differentiable ℂ Z_L
  diff_L : ∀ ρ ∈ Irr, Differentiable ℂ (L ρ)
  factorization_gt_one : ∀ s : ℂ, 1 < s.re → Z_L s = Z_K s * ∏ ρ ∈ Irr, (L ρ s) ^ (deg ρ)
  erh_Z_L : ∀ s : ℂ, 0 < s.re → Z_L s = 0 → s.re = 1 / 2

-- ============================================================================
-- Section 2: Definitions for Corollary Ü-2B* & Ü-4A* (SL₂ / GL₂ Towers & Goursat)
-- ============================================================================

/-- Elementary upper-triangular transvection `T₁₂(a) = [[1, a], [0, 1]] ∈ SL₂(R)`. -/
def sl2Transvection12 {R : Type*} [CommRing R] (a : R) :
    Matrix.SpecialLinearGroup (Fin 2) R :=
  ⟨!![1, a; 0, 1], by simp⟩

/-- Elementary lower-triangular transvection `T₂₁(b) = [[1, 0], [b, 1]] ∈ SL₂(R)`. -/
def sl2Transvection21 {R : Type*} [CommRing R] (b : R) :
    Matrix.SpecialLinearGroup (Fin 2) R :=
  ⟨!![1, 0; b, 1], by simp⟩

/-- Diagonal element `D(u) = [[u, 0], [0, u⁻¹]] ∈ SL₂(R)` associated to a unit `u : Rˣ`. -/
def sl2Diag {R : Type*} [CommRing R] (u : Rˣ) :
    Matrix.SpecialLinearGroup (Fin 2) R :=
  ⟨!![(u : R), 0; 0, ((u⁻¹ : Rˣ) : R)], by simp⟩

/-- Subgroup `E₂(R) ≤ SL₂(R)` generated by all upper and lower elementary transvections. -/
def sl2ElemSubgroup (R : Type*) [CommRing R] :
    Subgroup (Matrix.SpecialLinearGroup (Fin 2) R) :=
  Subgroup.closure
    (Set.range (sl2Transvection12 (R := R)) ∪ Set.range (sl2Transvection21 (R := R)))

/-- Canonical inclusion homomorphism `SL₂(R) →* GL₂(R)`. -/
def sl2ToGL2 {R : Type*} [CommRing R] :
    Matrix.SpecialLinearGroup (Fin 2) R →* Matrix.GeneralLinearGroup (Fin 2) R where
  toFun s :=
    ⟨s.1, (s⁻¹).1,
      by rw [← Matrix.SpecialLinearGroup.coe_mul, mul_inv_cancel, Matrix.SpecialLinearGroup.coe_one],
      by rw [← Matrix.SpecialLinearGroup.coe_mul, inv_mul_cancel, Matrix.SpecialLinearGroup.coe_one]⟩
  map_one' := by ext i j; simp
  map_mul' x y := by ext i j; simp

/-- Canonical mod-`p` reduction homomorphism `SL₂(ℤ/p²ℤ) →* SL₂(ℤ/pℤ)`. -/
def modPSqToModP (p : ℕ) :
    Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2)) →*
      Matrix.SpecialLinearGroup (Fin 2) (ZMod p) :=
  Matrix.SpecialLinearGroup.map (ZMod.castHom (dvd_pow_self p (by decide : 2 ≠ 0)) (ZMod p))

/-- Canonical mod-`p` reduction homomorphism `SL₂(ℤ/pⁿℤ) →* SL₂(ℤ/pℤ)` for arbitrary level `n ≥ 1`. -/
def modPPowToModP (p n : ℕ) (hn : 1 ≤ n) :
    Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)) →*
      Matrix.SpecialLinearGroup (Fin 2) (ZMod p) :=
  Matrix.SpecialLinearGroup.map
    (ZMod.castHom (dvd_pow_self p (Nat.ne_of_gt (Nat.lt_of_lt_of_le Nat.zero_lt_one hn))) (ZMod p))

/-- Transition homomorphism `SL₂(ℤ/pᵐℤ) →* SL₂(ℤ/pⁿℤ)` for `n ≤ m`. -/
def modPPowTransition (p n m : ℕ) (hnm : n ≤ m) :
    Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ m)) →*
      Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)) :=
  Matrix.SpecialLinearGroup.map (ZMod.castHom (pow_dvd_pow p hnm) (ZMod (p ^ n)))

/-- Matrix mod-`p` reduction `GL₂(ℤ/pⁿℤ) → Matrix (Fin 2) (Fin 2) (ZMod p)` for `n ≥ 1`. -/
def gl2ModPPowMatrix (p n : ℕ) (hn : 1 ≤ n)
    (g : Matrix.GeneralLinearGroup (Fin 2) (ZMod (p ^ n))) :
    Matrix (Fin 2) (Fin 2) (ZMod p) :=
  g.1.map (ZMod.castHom (dvd_pow_self p (Nat.ne_of_gt (Nat.lt_of_lt_of_le Nat.zero_lt_one hn))) (ZMod p))

/-- Congruence kernel `K_p = ker(SL₂(ℤ/p²ℤ) → SL₂(ℤ/pℤ))`. -/
def sl2CongruenceKernel (p : ℕ) :
    Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2))) :=
  (modPSqToModP p).ker

/-- Canonical `p`-lift `𝔽_p → ℤ/p²ℤ` sending `x mod p` to `p · x mod p²`. -/
def pLiftZMod (p : ℕ) (x : ZMod p) : ZMod (p ^ 2) :=
  (p : ZMod (p ^ 2)) * (x.val : ZMod (p ^ 2))

/-- Trace-zero Lie algebra embedding `𝔰𝔩₂(𝔽_p) ≅ (𝔽_p)³ → SL₂(ℤ/p²ℤ)` given by
`(a, b, c) ↦ I + p [[a, b], [c, -a]]`. -/
def lieEmbedModPSq (p : ℕ) (a b c : ZMod p) :
    Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2)) :=
  ⟨!![1 + pLiftZMod p a, pLiftZMod p b; pLiftZMod p c, 1 - pLiftZMod p a], by
    have hp2 : ((p : ZMod (p ^ 2)) ^ 2) = 0 := by
      norm_cast
      exact ZMod.natCast_self (p ^ 2)
    simp only [pLiftZMod, Matrix.det_fin_two_of]
    calc
      (1 + (p : ZMod (p ^ 2)) * (a.val : ZMod (p ^ 2))) *
            (1 - (p : ZMod (p ^ 2)) * (a.val : ZMod (p ^ 2))) -
          (p : ZMod (p ^ 2)) * (b.val : ZMod (p ^ 2)) *
            ((p : ZMod (p ^ 2)) * (c.val : ZMod (p ^ 2)))
        = 1 - ((p : ZMod (p ^ 2)) ^ 2) *
            ((a.val : ZMod (p ^ 2)) ^ 2 + (b.val : ZMod (p ^ 2)) * (c.val : ZMod (p ^ 2))) := by
            ring
      _ = 1 := by rw [hp2]; ring⟩

/-- Explicit diagonal subgroup `Δ_R = {(g, g) | g ∈ SL₂(R)} ≤ SL₂(R) × SL₂(R)`. -/
def sl2DiagonalSubgroup (R : Type*) [CommRing R] :
    Subgroup (Matrix.SpecialLinearGroup (Fin 2) R × Matrix.SpecialLinearGroup (Fin 2) R) where
  carrier := {x | x.1 = x.2}
  mul_mem' {a b} ha hb := by simp only [Set.mem_setOf_eq] at *; rw [Prod.fst_mul, Prod.snd_mul, ha, hb]
  one_mem' := rfl
  inv_mem' {a} ha := by simp only [Set.mem_setOf_eq] at *; rw [Prod.fst_inv, Prod.snd_inv, ha]

/-- Predicate expressing that `G ≤ SL₂(𝔽_p) × SL₂(𝔽_p)` is contained in the projective graph
`{(x, ± φ(x))}` of a projective endomorphism `φ : SL₂(𝔽_p) → SL₂(𝔽_p)` (corresponding to a
projective representation isomorphism `ℙ E₁[p] ≅ ℙ E₂[p]`). -/
def IsProjectiveSL2Graph {p : ℕ}
    (G : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod p) ×
      Matrix.SpecialLinearGroup (Fin 2) (ZMod p))) : Prop :=
  ∃ φ : Matrix.SpecialLinearGroup (Fin 2) (ZMod p) → Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
    (∀ x₁ x₂, φ (x₁ * x₂) = φ x₁ * φ x₂ ∨ φ (x₁ * x₂) = -(φ x₁ * φ x₂)) ∧
    ∀ x y, (x, y) ∈ G → y = φ x ∨ y = -φ x

/-- Pairwise projection homomorphism `(Fin m → G) →* G × G` onto coordinates `(i, j)`. -/
def pairProjHom {G : Type*} [Group G] {m : ℕ} (i j : Fin m) : (Fin m → G) →* G × G where
  toFun f := (f i, f j)
  map_one' := rfl
  map_mul' _ _ := rfl

-- ============================================================================
-- Section 3: Definitions for Corollary Ü-3* (KAM Small Divisors & Complex Strip)
-- ============================================================================

/-- Integer `ℓ^∞` resonance norm `‖k‖_∞ = max_i |k_i|` on `ℤ^d`. -/
def intSupNorm {d : ℕ} (k : Fin d → ℤ) : ℕ :=
  Finset.univ.sup fun i => (k i).natAbs

/-- Inhomogeneous linear resonance form `k₀ + ∑_{i=1}^d k_i α_i`. -/
def inhomResonance {d : ℕ} (α : Fin d → ℝ) (k₀ : ℤ) (k : Fin d → ℤ) : ℝ :=
  (k₀ : ℝ) + ∑ i : Fin d, (k i : ℝ) * α i

/-- Discrete-time trigonometric KAM small divisor `exp(2 π i (k · α)) - 1` on `𝕋^d`. -/
noncomputable def trigSmallDivisor {d : ℕ} (α : Fin d → ℝ) (k : Fin d → ℤ) : ℂ :=
  Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (∑ i : Fin d, ((k i : ℝ) : ℂ) * (α i : ℂ))) - 1

/-- Effective simultaneous inhomogeneous Diophantine condition on `α ∈ ℝ^d` (`d ≥ 1`) with explicit
constant `γ > 0` and exponent `τ > 0`. -/
def EffectiveDiophantineDatum (d : ℕ) (α : Fin d → ℝ) (γ τ : ℝ) : Prop :=
  1 ≤ d ∧ 0 < γ ∧ 0 < τ ∧
    ∀ (k₀ : ℤ) (k : Fin d → ℤ), k ≠ 0 →
      γ * ((intSupNorm k : ℝ) ^ (-τ)) ≤ |inhomResonance α k₀ k|

/-- Fourier modes `û_k` solving the discrete-time KAM cohomological equation on `𝕋^d`. -/
noncomputable def homologicalTrigCoeff {d : ℕ} (α : Fin d → ℝ)
    (vHat : (Fin d → ℤ) → ℂ) (k : Fin d → ℤ) : ℂ :=
  if k = 0 then 0 else vHat k / trigSmallDivisor α k

/-- Complex analytic strip `{z ∈ ℂ^d | ∀ i, |Im(z_i)| ≤ ρ}` around `ℝ^d / ℤ^d`. -/
def complexAnalyticStrip (d : ℕ) (ρ : ℝ) : Set (Fin d → ℂ) :=
  {z : Fin d → ℂ | ∀ i : Fin d, |(z i).im| ≤ ρ}

/-- Reconstructed complex trigonometric Fourier polynomial `∑_{k ∈ F} c_k exp(2 π i (k · z))` on `ℂ^d`. -/
noncomputable def fourierTrigPoly {d : ℕ} (F : Finset (Fin d → ℤ))
    (c : (Fin d → ℤ) → ℂ) (z : Fin d → ℂ) : ℂ :=
  ∑ k ∈ F, c k * Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (∑ i : Fin d, ((k i : ℝ) : ℂ) * z i))

/-- Distance `dist(k · α, ℤ) = |-⌊k · α + 1/2⌋ + k · α|` from `k · α` to the nearest integer. -/
noncomputable def nearestIntDist {d : ℕ} (α : Fin d → ℝ) (k : Fin d → ℤ) : ℝ :=
  |(-((Int.floor ((∑ i : Fin d, (k i : ℝ) * α i) + 1 / 2)) : ℝ)) +
    ∑ i : Fin d, (k i : ℝ) * α i|

/-- Finite resonance box `{k ∈ ℤ^d | k ≠ 0 ∧ ‖k‖_∞ ≤ B}` of non-zero modes up to `B`. -/
def nonZeroBoundedModes (d B : ℕ) : Finset (Fin d → ℤ) :=
  (Fintype.piFinset (fun _ : Fin d => Finset.Icc (-(B : ℤ)) (B : ℤ))).filter (fun k => k ≠ 0)

/-- Explicit closed-form Diophantine constant
`γ_expl(α, τ, B) = min(1, min_{0 < ‖k‖_∞ ≤ B} ‖k‖_∞^τ · dist(k · α, ℤ))` constructed from a
large-norm Subspace/Roth threshold `B`. -/
noncomputable def explicitDiophantineGamma {d : ℕ} (α : Fin d → ℝ) (τ : ℝ) (B : ℕ) : ℝ :=
  (nonZeroBoundedModes d B).fold min 1
    (fun k => ((intSupNorm k : ℝ) ^ τ) * nearestIntDist α k)

-- ============================================================================
-- Section 4: The Four Target Theorems (Frozen Specification Signatures v5)
-- ============================================================================

/-- **Theorem 1 (`Corollary Ü-1A*` — Global Artin-GRH & Exclusion of Landau–Siegel Zeros):**
1. From any `ArtinLFactorizationDatum`, complex analytic continuation extends the Artin
   factorization from `1 < Re(s)` to all `s ∈ ℂ`, localizes every right-half-plane zero
   (`0 < Re(s)`) of every `L ρ` (`ρ ∈ Irr`) onto `Re(s) = 1 / 2` (with `(1 - s).re = 1 / 2`),
   proves non-vanishing on `Re(s) = 1`, and excludes all real Landau–Siegel zeros on `(1 / 2, 1]`;
2. **Concrete NumberField & Galois-Representation Bridge (`AlpogeERHStatement` +
   `AlpogeArtinHolomorphyStatement`):** Under Alpöge's verbatim `AlpogeERHStatement` and
   `AlpogeArtinHolomorphyStatement`, for **every** finite Galois extension `L / K` of number fields
   and every finite family `Irr` of nontrivial irreducible finite-dimensional complex
   representations `ρ i : Representation ℂ (L ≃ₐ[K] L) (V i)` satisfying the classical regular-
   representation Euler-product identity on `1 < Re(s)`:
   - There exist local Euler factors `P i v` (`alpogeIsEulerFactor (ρ i) v (P i v)`) and entire
     Artin `L`-functions `f i : ℂ → ℂ` individually coupled to `ρ i` via `HasProd` on `1 < Re(s)`
     and satisfying the Artin factorization on `1 < Re(s)`;
   - Every entire family `f i` individually coupled to `ρ i` via a given local Euler-factor family
     `P i` (`alpogeIsEulerFactor (ρ i) v (P i v)`) and `HasProd` on `1 < Re(s)` is **uniquely
     determined on all of `ℂ` for that `P`** (`f i s = f' i s`, precluding equal-degree factor
     twists such as `e^s / e^{-s}`) and satisfies full Artin-GRH on `0 < Re(s)`, non-vanishing on
     `Re(s) = 1`, and complete exclusion of real Landau–Siegel zeros on `(1 / 2, 1]`;
3. Explicit non-vacuous degree-2 witness `D₀` with genuine off-real critical-line zeros at `1 / 2 ± I`
   and `Z_L(1) ≠ 0`. -/
theorem alpoge_cor1_artin_grh_and_no_siegel_zero :
    (∀ {ι : Type} [DecidableEq ι] (D : ArtinLFactorizationDatum ι),
      (∀ s : ℂ, D.Z_L s = D.Z_K s * ∏ ρ ∈ D.Irr, (D.L ρ s) ^ (D.deg ρ)) ∧
      (∀ ρ ∈ D.Irr, ∀ s : ℂ, 0 < s.re → D.L ρ s = 0 → s.re = 1 / 2 ∧ (1 - s).re = 1 / 2) ∧
      (∀ s : ℂ, s.re = 1 → D.Z_L s ≠ 0 ∧ ∀ ρ ∈ D.Irr, D.L ρ s ≠ 0) ∧
      (∀ β : ℝ, 1 / 2 < β → β ≤ 1 → D.Z_L (β : ℂ) ≠ 0 ∧ ∀ ρ ∈ D.Irr, D.L ρ (β : ℂ) ≠ 0)) ∧
    (AlpogeERHStatement →
      AlpogeArtinHolomorphyStatement →
      ∀ (K L : Type) [Field K] [NumberField K] [Field L] [NumberField L]
        [Algebra K L] [IsGalois K L] {ι : Type} [DecidableEq ι] (Irr : Finset ι)
        (V : ι → Type) [∀ i, AddCommGroup (V i)] [∀ i, Module ℂ (V i)]
        [∀ i, FiniteDimensional ℂ (V i)]
        (ρ : ∀ i, Representation ℂ (L ≃ₐ[K] L) (V i)),
        (∀ i ∈ Irr, Nontrivial (V i)) →
        (∀ i ∈ Irr, ∀ W : Submodule ℂ (V i),
          (∀ g : L ≃ₐ[K] L, ∀ x ∈ W, ρ i g x ∈ W) → W = ⊥ ∨ W = ⊤) →
        (∀ i ∈ Irr, ∃ g : L ≃ₐ[K] L, ρ i g ≠ 1) →
        (∀ (P : ∀ i, IsDedekindDomain.HeightOneSpectrum (𝓞 K) → ℂ → ℂ) (f : ι → ℂ → ℂ),
          (∀ i ∈ Irr, ∀ v, alpogeIsEulerFactor (ρ i) v (P i v)) →
          (∀ i ∈ Irr, ∀ s : ℂ, 1 < s.re →
            HasProd (fun v => (P i v ((Ideal.absNorm v.asIdeal : ℂ) ^ (-s)))⁻¹) (f i s)) →
          ∀ s : ℂ, 1 < s.re →
            NumberField.dedekindZeta L s =
              NumberField.dedekindZeta K s *
                ∏ i ∈ Irr, (f i s) ^ (Module.finrank ℂ (V i))) →
        (∃ (P : ∀ i, IsDedekindDomain.HeightOneSpectrum (𝓞 K) → ℂ → ℂ) (f : ι → ℂ → ℂ),
          (∀ i ∈ Irr, ∀ v, alpogeIsEulerFactor (ρ i) v (P i v)) ∧
          (∀ i ∈ Irr, Differentiable ℂ (f i)) ∧
          (∀ i ∈ Irr, ∀ s : ℂ, 1 < s.re →
            HasProd (fun v => (P i v ((Ideal.absNorm v.asIdeal : ℂ) ^ (-s)))⁻¹) (f i s)) ∧
          (∀ s : ℂ, 1 < s.re →
            NumberField.dedekindZeta L s =
              NumberField.dedekindZeta K s *
                ∏ i ∈ Irr, (f i s) ^ (Module.finrank ℂ (V i)))) ∧
        (∀ (P : ∀ i, IsDedekindDomain.HeightOneSpectrum (𝓞 K) → ℂ → ℂ) (f : ι → ℂ → ℂ),
          (∀ i ∈ Irr, ∀ v, alpogeIsEulerFactor (ρ i) v (P i v)) →
          (∀ i ∈ Irr, Differentiable ℂ (f i)) →
          (∀ i ∈ Irr, ∀ s : ℂ, 1 < s.re →
            HasProd (fun v => (P i v ((Ideal.absNorm v.asIdeal : ℂ) ^ (-s)))⁻¹) (f i s)) →
          (∀ f' : ι → ℂ → ℂ,
            (∀ i ∈ Irr, Differentiable ℂ (f' i)) →
            (∀ i ∈ Irr, ∀ s : ℂ, 1 < s.re →
              HasProd (fun v => (P i v ((Ideal.absNorm v.asIdeal : ℂ) ^ (-s)))⁻¹) (f' i s)) →
            ∀ i ∈ Irr, ∀ s : ℂ, f i s = f' i s) ∧
          (∀ i ∈ Irr, ∀ s : ℂ, 0 < s.re → f i s = 0 → s.re = 1 / 2) ∧
          (∀ i ∈ Irr, ∀ s : ℂ, s.re = 1 → f i s ≠ 0) ∧
          (∀ i ∈ Irr, ∀ β : ℝ, 1 / 2 < β → β ≤ 1 → f i (β : ℂ) ≠ 0))) ∧
    (∃ D₀ : ArtinLFactorizationDatum Unit,
      () ∈ D₀.Irr ∧ D₀.deg () = 2 ∧
      D₀.L () (1 / 2 + Complex.I) = 0 ∧
      D₀.L () (1 / 2 - Complex.I) = 0 ∧
      D₀.Z_L 1 ≠ 0) := by
  sorry

/-- **Theorem 2 (`Corollary Ü-2B*` — Serre's Full Mod-`pⁿ` Frattini Tower & `GL₂` Upgrade):**
For every prime `p ≥ 5`:
1. `2` and `3 = 2² - 1` are units in `ZMod p`, `lieEmbedModPSq p` is an exact additive-to-multiplicative
   bijection `(ZMod p)³ ≃ sl2CongruenceKernel p`, and commutators + `p`-th powers of mod-`p` lifts of
   `T₁₂(1)` and `T₂₁(1)` explicitly generate `sl2CongruenceKernel p`;
2. **All Prime-Power Levels `n ≥ 1` & Projective-System Closure:** Every subgroup
   `H ≤ SL₂(ℤ/pⁿℤ)` (`1 ≤ n`) mapping surjectively onto `SL₂(𝔽_p)` equals `⊤ = SL₂(ℤ/pⁿℤ)`, and
   for every projective family of subgroups `(H_n)_{n ≥ 1}` surjective at `n = 1`, every compatible
   thread `(x_n)_{n ≥ 1}` in `lim_{←} SL₂(ℤ/pⁿℤ)` lies in `H_n` at every level `n ≥ 1`;
3. **`GL₂(ℤ/pⁿℤ)` Derived Determinant-Fiber Upgrade:** Every subgroup `H̃ ≤ GL₂(ℤ/pⁿℤ)` (`1 ≤ n`)
   whose mod-`p` matrix image contains `SL₂(𝔽_p)` automatically contains `sl2ToGL2(SL₂(ℤ/pⁿℤ))` and
   equals the exact determinant preimage `{A ∈ GL₂(ℤ/pⁿℤ) | ∃ B ∈ H̃, A.1.det = B.1.det}` (in
   particular `H̃ = ⊤` whenever `det : H̃ → (ℤ/pⁿℤ)ˣ` is surjective);
4. Explicit non-vacuous witness at `p = 5`. -/
theorem alpoge_cor2_serre_padic_frattini_step_mod_psq :
    (∀ (p : ℕ) [Fact p.Prime], 5 ≤ p →
      IsUnit (2 : ZMod p) ∧ IsUnit ((2 ^ 2 - 1 : ZMod p)) ∧
      (∀ a₁ b₁ c₁ a₂ b₂ c₂ : ZMod p,
        lieEmbedModPSq p (a₁ + a₂) (b₁ + b₂) (c₁ + c₂) =
          lieEmbedModPSq p a₁ b₁ c₁ * lieEmbedModPSq p a₂ b₂ c₂) ∧
      (∀ a b c : ZMod p, lieEmbedModPSq p a b c ∈ sl2CongruenceKernel p) ∧
      (∀ k ∈ sl2CongruenceKernel p,
        ∃! t : ZMod p × ZMod p × ZMod p, lieEmbedModPSq p t.1 t.2.1 t.2.2 = k) ∧
      (∀ u : (ZMod (p ^ 2))ˣ,
        sl2Diag u * lieEmbedModPSq p 0 1 0 * (sl2Diag u)⁻¹ * (lieEmbedModPSq p 0 1 0)⁻¹ =
          lieEmbedModPSq p 0 (((ZMod.castHom (dvd_pow_self p (by decide : 2 ≠ 0)) (ZMod p)) (u : ZMod (p ^ 2))) ^ 2 - 1) 0) ∧
      (sl2Transvection21 (1 : ZMod (p ^ 2)) * lieEmbedModPSq p 0 1 0 *
          (sl2Transvection21 (1 : ZMod (p ^ 2)))⁻¹ * (lieEmbedModPSq p 0 1 0)⁻¹ =
        lieEmbedModPSq p (-1) 0 (-1)) ∧
      (∀ g : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2)),
        modPSqToModP p g = sl2Transvection12 1 → g ^ p = lieEmbedModPSq p 0 1 0) ∧
      (∀ g : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2)),
        modPSqToModP p g = sl2Transvection21 1 → g ^ p = lieEmbedModPSq p 0 0 1) ∧
      (∀ (n : ℕ) (hn : 1 ≤ n)
          (H : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)))),
        Function.Surjective (fun h : H => modPPowToModP p n hn h.1) → H = ⊤) ∧
      (∀ (H : ∀ n : ℕ, 1 ≤ n → Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)))),
        (∀ (n m : ℕ) (hn : 1 ≤ n) (hm : 1 ≤ m) (hnm : n ≤ m),
          H n hn = (H m hm).map (modPPowTransition p n m hnm)) →
        H 1 (le_refl 1) = ⊤ →
        (∀ (n : ℕ) (hn : 1 ≤ n), H n hn = ⊤) ∧
        ∀ (x : ∀ n : ℕ, 1 ≤ n → Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n))),
          (∀ (n m : ℕ) (hn : 1 ≤ n) (hm : 1 ≤ m) (hnm : n ≤ m),
            modPPowTransition p n m hnm (x m hm) = x n hn) →
          ∀ (n : ℕ) (hn : 1 ≤ n), x n hn ∈ H n hn) ∧
      (∀ (n : ℕ) (hn : 1 ≤ n)
          (Htilde : Subgroup (Matrix.GeneralLinearGroup (Fin 2) (ZMod (p ^ n)))),
        (∀ s : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
          ∃ g ∈ Htilde, gl2ModPPowMatrix p n hn g = s.1) →
        (∀ s : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)), sl2ToGL2 s ∈ Htilde) ∧
        (∀ A : Matrix.GeneralLinearGroup (Fin 2) (ZMod (p ^ n)),
          A ∈ Htilde ↔ ∃ B ∈ Htilde, A.1.det = B.1.det) ∧
        (Function.Surjective (fun g : Htilde => Matrix.GeneralLinearGroup.det g.1) →
          Htilde = ⊤))) ∧
    (Nat.Prime 5 ∧
      lieEmbedModPSq 5 0 1 0 ∈ sl2CongruenceKernel 5 ∧
      lieEmbedModPSq 5 0 1 0 ≠ 1) := by
  sorry

/-- **Theorem 3 (`Corollary Ü-3*` — Threshold-to-`γ` Bridge, Complex-Strip KAM Solution & `√2`):**
1. **Threshold-to-Global Diophantine Constant Construction (`1 ≤ d`):** For any `d ≥ 1`, `τ > 0`,
   threshold `B ≥ 1`, and `ℚ`-linearly independent `(1, α₁, …, α_d)` satisfying a large-norm
   `EffectiveSubspace` / `EffectiveRoth` bound `B < intSupNorm k → ‖k‖_∞^{-τ} ≤ |k₀ + k · α|`, the
   explicit closed-form constant `explicitDiophantineGamma α τ B` satisfies
   `0 < explicitDiophantineGamma α τ B` and
   `EffectiveDiophantineDatum d α (explicitDiophantineGamma α τ B) τ`;
2. **Trigonometric Small-Divisor Bound & Complex-Strip Holomorphic Cohomological Solution:** From any
   `EffectiveDiophantineDatum d α γ τ`:
   - Every `k ≠ 0` satisfies `1 ≤ intSupNorm k`,
     `‖trigSmallDivisor α k‖ = 2 * |sin(π (k · α))| ≥ 4 * γ * ‖k‖_∞^{-τ} > 0`, and
     `homologicalTrigCoeff α vHat k * trigSmallDivisor α k = vHat k`;
   - For every finite non-zero mode set `F` (`0 ∉ F`), the reconstructed complex Fourier solution
     `u(z) = fourierTrigPoly F (homologicalTrigCoeff α vHat) z` is entire in each complex coordinate
     `z_j ∈ ℂ`, satisfies the exact cohomological difference equation
     `u(z + α) - u(z) = fourierTrigPoly F vHat z` on all `z ∈ ℂ^d`, and satisfies on the shrunk
     complex analytic strip `complexAnalyticStrip d ((σ - δ) / (2 * π * d))` (`0 < δ`, `δ ≤ σ`) the
     uniform supremum bound with factor `(4 * γ)⁻¹ * (τ / (e * δ)) ^ τ`, together with the weighted
     mode-sum, exponential UV-remainder (`N ≤ intSupNorm k`), and infinite `∑'` bounds;
3. **Unconditional Algebraic Witness (`d = 1`, `α = (√2)`):** `Irrational (Real.sqrt 2)` and
   `EffectiveDiophantineDatum 1 (fun _ => Real.sqrt 2) (1 / 4) (1 + 1 / ((n : ℝ) + 1))` for all `n : ℕ`. -/
theorem alpoge_cor3_explicit_kam_small_divisor_step :
    (∀ {d : ℕ} (hd : 1 ≤ d) (α : Fin d → ℝ) (τ : ℝ) (hτ : 0 < τ) (B : ℕ) (hB : 1 ≤ B),
      (∀ (k₀ : ℤ) (k : Fin d → ℤ), k ≠ 0 → inhomResonance α k₀ k ≠ 0) →
      (∀ (k₀ : ℤ) (k : Fin d → ℤ), B < intSupNorm k →
        ((intSupNorm k : ℝ) ^ (-τ)) ≤ |inhomResonance α k₀ k|) →
      0 < explicitDiophantineGamma α τ B ∧
        EffectiveDiophantineDatum d α (explicitDiophantineGamma α τ B) τ) ∧
    (∀ {d : ℕ} {α : Fin d → ℝ} {γ τ : ℝ},
      EffectiveDiophantineDatum d α γ τ →
      (∀ k : Fin d → ℤ, k ≠ 0 →
        1 ≤ intSupNorm k ∧
        ‖trigSmallDivisor α k‖ =
          2 * |Real.sin (Real.pi * (∑ i : Fin d, (k i : ℝ) * α i))| ∧
        4 * γ * ((intSupNorm k : ℝ) ^ (-τ)) ≤ ‖trigSmallDivisor α k‖ ∧
        trigSmallDivisor α k ≠ 0 ∧
        ∀ vHat : (Fin d → ℤ) → ℂ,
          homologicalTrigCoeff α vHat k * trigSmallDivisor α k = vHat k) ∧
      (∀ (vHat : (Fin d → ℤ) → ℂ) (F : Finset (Fin d → ℤ)) (σ δ : ℝ) (N : ℕ),
        (0 : Fin d → ℤ) ∉ F → 0 < δ →
        (∀ (z : Fin d → ℂ) (j : Fin d),
          Differentiable ℂ (fun w : ℂ =>
            fourierTrigPoly F (homologicalTrigCoeff α vHat) (Function.update z j w))) ∧
        (∀ z : Fin d → ℂ,
          fourierTrigPoly F (homologicalTrigCoeff α vHat) (fun i => z i + (α i : ℂ)) -
            fourierTrigPoly F (homologicalTrigCoeff α vHat) z =
            fourierTrigPoly F vHat z) ∧
        (δ ≤ σ →
          ∀ z ∈ complexAnalyticStrip d ((σ - δ) / (2 * Real.pi * (d : ℝ))),
            ‖fourierTrigPoly F (homologicalTrigCoeff α vHat) z‖ ≤
              (4 * γ)⁻¹ * ((τ / (Real.exp 1 * δ)) ^ τ) *
                ∑ k ∈ F, ‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ))) ∧
        (∑ k ∈ F,
            ‖homologicalTrigCoeff α vHat k‖ * Real.exp ((σ - δ) * (intSupNorm k : ℝ)) ≤
          (4 * γ)⁻¹ * ((τ / (Real.exp 1 * δ)) ^ τ) *
            ∑ k ∈ F, ‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ))) ∧
        (∑ k ∈ F.filter (fun k => N ≤ intSupNorm k),
            ‖homologicalTrigCoeff α vHat k‖ * Real.exp ((σ - δ) * (intSupNorm k : ℝ)) ≤
          (4 * γ)⁻¹ * ((2 * τ / (Real.exp 1 * δ)) ^ τ) * Real.exp (-(δ / 2) * (N : ℝ)) *
            ∑ k ∈ F, ‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ)))) ∧
      (∀ (vHat : (Fin d → ℤ) → ℂ) (kSeq : ℕ → (Fin d → ℤ)) (σ δ : ℝ),
        (∀ m : ℕ, kSeq m ≠ 0) → 0 < δ →
        Summable (fun m : ℕ => ‖vHat (kSeq m)‖ * Real.exp (σ * (intSupNorm (kSeq m) : ℝ))) →
        Summable (fun m : ℕ =>
            ‖homologicalTrigCoeff α vHat (kSeq m)‖ *
              Real.exp ((σ - δ) * (intSupNorm (kSeq m) : ℝ))) ∧
          (∑' m : ℕ,
              ‖homologicalTrigCoeff α vHat (kSeq m)‖ *
                Real.exp ((σ - δ) * (intSupNorm (kSeq m) : ℝ)) ≤
            (4 * γ)⁻¹ * ((τ / (Real.exp 1 * δ)) ^ τ) *
              ∑' m : ℕ, ‖vHat (kSeq m)‖ * Real.exp (σ * (intSupNorm (kSeq m) : ℝ))))) ∧
    (Irrational (Real.sqrt 2) ∧
      ∀ n : ℕ,
        EffectiveDiophantineDatum 1 (fun _ => Real.sqrt 2) (1 / 4) (1 + 1 / ((n : ℝ) + 1))) := by
  sorry

/-- **Theorem 4 (`Corollary Ü-4A*` — Projective-Graph Dichotomy, `m`-Factor Ribet–Goursat & `GL₂` Fiber Product):**
1. Over every field `F`, elementary transvections generate `SL₂(F)` (`sl2ElemSubgroup F = ⊤`);
2. For every prime `p ≥ 5`:
   - Projective simplicity: every normal subgroup `N ◁ SL₂(𝔽_p)` containing `g₀ ∉ {1, -1}` equals `⊤`;
   - Transvection/kernel Goursat criterion and **Projective-Graph Dichotomy**: any subgroup
     `G ≤ SL₂(𝔽_p) × SL₂(𝔽_p)` with surjective factor projections that is not a projective graph
     (`¬ IsProjectiveSL2Graph G`) contains a non-central kernel witness `(1, g₀)` (`g₀ ∉ {1, -1}`)
     and satisfies `G = ⊤`;
   - **`m`-Factor Ribet–Goursat Product & Mod-`pⁿ` / `GL₂(ℤ/pⁿℤ)^m` Equal-Determinant Fiber Product:**
     For every `m ≥ 1`, any subgroup `G_m ≤ (Fin m → SL₂(𝔽_p))` with surjective single-factor
     projections and pairwise non-projective-graph projections (`∀ i ≠ j, ¬ IsProjectiveSL2Graph ...`)
     satisfies `G_m = ⊤`; for every `m ≥ 1, n ≥ 1`, every subgroup
     `G_{m,n} ≤ (Fin m → SL₂(ℤ/pⁿℤ))` with mod-`p` image `⊤` satisfies `G_{m,n} = ⊤`; and for every
     `m ≥ 1, n ≥ 1`, every equal-determinant subgroup `G_gl ≤ (Fin m → GL₂(ℤ/pⁿℤ))` whose mod-`p`
     matrix image contains `Fin m → SL₂(𝔽_p)` contains `Fin m → SL₂(ℤ/pⁿℤ)` and equals the exact
     equal-determinant fiber product
     `{f : Fin m → GL₂(ℤ/pⁿℤ) | (∀ i j, (f i).1.det = (f j).1.det) ∧ ∃ h ∈ G_gl, ∀ i, (f i).1.det = (h i).1.det}`;
3. **Explicit Diagonal Sharpness (`sl2DiagonalSubgroup (ZMod 5)`):** Both factor projections of
   `sl2DiagonalSubgroup (ZMod 5)` are surjective onto `SL₂(𝔽₅)`, `IsProjectiveSL2Graph (sl2DiagonalSubgroup (ZMod 5))`
   holds, `(1, sl2Transvection12 1) ∉ sl2DiagonalSubgroup (ZMod 5)`, and
   `sl2DiagonalSubgroup (ZMod 5) ≠ ⊤`. -/
theorem alpoge_cor4_goursat_sl2_product_surjectivity :
    (∀ (F : Type) [Field F], sl2ElemSubgroup F = ⊤) ∧
    (∀ (p : ℕ) [Fact p.Prime], 5 ≤ p →
      (∀ (N : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod p))) [N.Normal],
        (∃ g₀ ∈ N, g₀ ≠ 1 ∧ g₀ ≠ -1) → N = ⊤) ∧
      (∀ G : Subgroup
          (Matrix.SpecialLinearGroup (Fin 2) (ZMod p) ×
            Matrix.SpecialLinearGroup (Fin 2) (ZMod p)),
        Function.Surjective (fun x : G => x.1.1) →
        Function.Surjective (fun x : G => x.1.2) →
        ¬ IsProjectiveSL2Graph G →
        (∃ g₀ : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
          g₀ ≠ 1 ∧ g₀ ≠ -1 ∧ ((1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod p)), g₀) ∈ G) ∧
        G = ⊤) ∧
      (∀ (m : ℕ) (hm : 1 ≤ m)
        (G_m : Subgroup (Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p))),
          (∀ (i : Fin m) (u : Matrix.SpecialLinearGroup (Fin 2) (ZMod p)),
            ∃ g ∈ G_m, g i = u) →
          (∀ i j : Fin m, i ≠ j →
            ¬ IsProjectiveSL2Graph (G_m.map (pairProjHom i j))) →
          G_m = ⊤) ∧
      (∀ (m n : ℕ) (hm : 1 ≤ m) (hn : 1 ≤ n)
          (G_mn : Subgroup (Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)))),
        (∀ f₀ : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
          ∃ g ∈ G_mn, ∀ i : Fin m, modPPowToModP p n hn (g i) = f₀ i) →
        G_mn = ⊤) ∧
      (∀ (m n : ℕ) (hm : 1 ≤ m) (hn : 1 ≤ n)
          (G_gl : Subgroup (Fin m → Matrix.GeneralLinearGroup (Fin 2) (ZMod (p ^ n)))),
        (∀ g ∈ G_gl, ∀ i j : Fin m, (g i).1.det = (g j).1.det) →
        (∀ f₀ : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
          ∃ g ∈ G_gl, ∀ i : Fin m, gl2ModPPowMatrix p n hn (g i) = (f₀ i).1) →
        (∀ f : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)),
          (fun i => sl2ToGL2 (f i)) ∈ G_gl) ∧
        (∀ A : Fin m → Matrix.GeneralLinearGroup (Fin 2) (ZMod (p ^ n)),
          A ∈ G_gl ↔
            ((∀ i j : Fin m, (A i).1.det = (A j).1.det) ∧
              ∃ B ∈ G_gl, ∀ i : Fin m, (A i).1.det = (B i).1.det)))) ∧
    (Function.Surjective (fun x : sl2DiagonalSubgroup (ZMod 5) => x.1.1) ∧
      Function.Surjective (fun x : sl2DiagonalSubgroup (ZMod 5) => x.1.2) ∧
      IsProjectiveSL2Graph (sl2DiagonalSubgroup (ZMod 5)) ∧
      ((1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod 5)), sl2Transvection12 1) ∉
        sl2DiagonalSubgroup (ZMod 5) ∧
      sl2DiagonalSubgroup (ZMod 5) ≠ ⊤) := by
  sorry

end ResearchProofs.Projects.AlpogeCorollaries

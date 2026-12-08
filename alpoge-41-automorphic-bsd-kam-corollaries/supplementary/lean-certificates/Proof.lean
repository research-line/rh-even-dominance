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
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Group
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NoncommRing
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Topology.Algebra.InfiniteSum.Basic
import Mathlib.Topology.Algebra.InfiniteSum.Defs
import Mathlib.Topology.Algebra.InfiniteSum.Order

open scoped BigOperators MatrixGroups NumberField

set_option autoImplicit false
set_option relaxedAutoImplicit false

namespace ResearchProofs.Projects.AlpogeCorollaries

/-!
# Machine-Checked Proofs for Corollaries Ü-1* to Ü-4* of Alpöge's 41 Statements
(`ResearchProofs.Projects.AlpogeCorollaries.Proof`, Revision v5 — `0 sorry`, `0 admit`, `0` custom axioms)

Complete machine-verified proofs matching `ResearchProofs.Projects.AlpogeCorollaries.Spec` (Revision v5)
character-for-character on all public definitions, structures, and theorem signatures.
-/

-- ============================================================================
-- Section 1: Verbatim Definitions for Corollary Ü-1A* (Artin-GRH & NumberField Bridge)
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
-- Section 2: Verbatim Definitions for Corollary Ü-2B* & Ü-4A* (SL₂ / GL₂ & Goursat)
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
-- Section 3: Verbatim Definitions for Corollary Ü-3* (KAM Small Divisors)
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
-- Section 4: Proof of Theorem 1 (`alpoge_cor1_artin_grh_and_no_siegel_zero`)
-- ============================================================================

private theorem differentiable_finset_prod {ι : Type*} [DecidableEq ι] (S : Finset ι)
    (g : ι → ℂ → ℂ) (hg : ∀ i ∈ S, Differentiable ℂ (g i)) :
    Differentiable ℂ (fun s : ℂ => ∏ i ∈ S, g i s) := by
  induction S using Finset.induction_on with
  | empty =>
    simp
  | @insert a S ha ih =>
    have ha_diff : Differentiable ℂ (g a) := hg a (Finset.mem_insert_self a S)
    have hS_diff : Differentiable ℂ (fun s : ℂ => ∏ i ∈ S, g i s) :=
      ih (fun i hi => hg i (Finset.mem_insert_of_mem hi))
    have hmul : Differentiable ℂ (fun s : ℂ => g a s * ∏ i ∈ S, g i s) :=
      ha_diff.mul hS_diff
    convert hmul using 1
    ext s
    exact Finset.prod_insert ha

private theorem entire_eq_of_eq_gt_one {f g : ℂ → ℂ} (hf : Differentiable ℂ f)
    (hg : Differentiable ℂ g) (heq : ∀ s : ℂ, 1 < s.re → f s = g s) (s : ℂ) :
    f s = g s := by
  have hfa : AnalyticOnNhd ℂ f Set.univ := fun z _ => hf.analyticAt z
  have hga : AnalyticOnNhd ℂ g Set.univ := fun z _ => hg.analyticAt z
  have hU_open : IsOpen {z : ℂ | 1 < z.re} := isOpen_lt continuous_const Complex.continuous_re
  have h2_mem : (2 : ℂ) ∈ {z : ℂ | 1 < z.re} := by simp
  have hev : f =ᶠ[nhds (2 : ℂ)] g :=
    Filter.eventually_of_mem (hU_open.mem_nhds h2_mem) (fun z hz => heq z hz)
  exact AnalyticOnNhd.eqOn_of_preconnected_of_eventuallyEq hfa hga isPreconnected_univ
    (Set.mem_univ (2 : ℂ)) hev (Set.mem_univ s)

private theorem artin_global_factorization {ι : Type} [DecidableEq ι]
    (D : ArtinLFactorizationDatum ι) (s : ℂ) :
    D.Z_L s = D.Z_K s * ∏ ρ ∈ D.Irr, (D.L ρ s) ^ (D.deg ρ) := by
  have h_prod_diff : Differentiable ℂ (fun z => ∏ ρ ∈ D.Irr, (D.L ρ z) ^ (D.deg ρ)) :=
    differentiable_finset_prod D.Irr (fun ρ z => (D.L ρ z) ^ (D.deg ρ))
      (fun ρ hρ => (D.diff_L ρ hρ).pow (D.deg ρ))
  exact entire_eq_of_eq_gt_one D.diff_Z_L (D.diff_Z_K.mul h_prod_diff) D.factorization_gt_one s

private theorem artin_zero_loc {ι : Type} [DecidableEq ι]
    (D : ArtinLFactorizationDatum ι) {ρ : ι} (hρ : ρ ∈ D.Irr) {s : ℂ}
    (hs : 0 < s.re) (h0 : D.L ρ s = 0) : s.re = 1 / 2 := by
  have hd : D.deg ρ ≠ 0 := Nat.ne_of_gt (Nat.lt_of_lt_of_le Nat.zero_lt_one (D.deg_pos ρ hρ))
  have hpow : (D.L ρ s) ^ (D.deg ρ) = 0 := by rw [h0, zero_pow hd]
  have hprod : ∏ ρ' ∈ D.Irr, (D.L ρ' s) ^ (D.deg ρ') = 0 :=
    Finset.prod_eq_zero hρ hpow
  have hZL : D.Z_L s = 0 := by rw [artin_global_factorization D s, hprod, mul_zero]
  exact D.erh_Z_L s hs hZL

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
  refine ⟨?_, ?_, ?_⟩
  · intro ι _ D
    refine ⟨artin_global_factorization D, ?_, ?_, ?_⟩
    · intro ρ hρ s hs h0
      have hre : s.re = 1 / 2 := artin_zero_loc D hρ hs h0
      refine ⟨hre, ?_⟩
      simp [hre]; norm_num
    · intro s hs1
      have hs_pos : 0 < s.re := by linarith
      refine ⟨?_, ?_⟩
      · intro hZ0
        have hre := D.erh_Z_L s hs_pos hZ0
        linarith
      · intro ρ hρ hL0
        have hre := artin_zero_loc D hρ hs_pos hL0
        linarith
    · intro β hβ1 _
      have hs_pos : 0 < ((β : ℂ)).re := by simp; linarith
      refine ⟨?_, ?_⟩
      · intro hZ0
        have hre := D.erh_Z_L (β : ℂ) hs_pos hZ0
        simp at hre
        linarith
      · intro ρ hρ hL0
        have hre := artin_zero_loc D hρ hs_pos hL0
        simp at hre
        linarith
  · intro hERH hArtin K L _ _ _ _ _ _ ι _ Irr V _ _ _ ρ hNontriv hIrred hNon1 hFact
    refine ⟨?_, ?_⟩
    · let P₀ : ∀ i, IsDedekindDomain.HeightOneSpectrum (𝓞 K) → ℂ → ℂ := fun i v =>
        if hi : i ∈ Irr then
          Classical.choose ((hArtin K L (V i) (ρ i) (hNontriv i hi) (hIrred i hi) (hNon1 i hi)).1 v)
        else fun _ => 1
      have hP₀ : ∀ i ∈ Irr, ∀ v, alpogeIsEulerFactor (ρ i) v (P₀ i v) := by
        intro i hi v
        dsimp only [P₀]
        rw [dif_pos hi]
        exact Classical.choose_spec
          ((hArtin K L (V i) (ρ i) (hNontriv i hi) (hIrred i hi) (hNon1 i hi)).1 v)
      let f₀ : ι → ℂ → ℂ := fun i =>
        if hi : i ∈ Irr then
          Classical.choose
            ((hArtin K L (V i) (ρ i) (hNontriv i hi) (hIrred i hi) (hNon1 i hi)).2
              (P₀ i) (hP₀ i hi))
        else fun _ => 1
      have hf₀_diff : ∀ i ∈ Irr, Differentiable ℂ (f₀ i) := by
        intro i hi
        dsimp only [f₀]
        rw [dif_pos hi]
        exact (Classical.choose_spec
          ((hArtin K L (V i) (ρ i) (hNontriv i hi) (hIrred i hi) (hNon1 i hi)).2
            (P₀ i) (hP₀ i hi))).1
      have hf₀_prod : ∀ i ∈ Irr, ∀ s : ℂ, 1 < s.re →
          HasProd (fun v => (P₀ i v ((Ideal.absNorm v.asIdeal : ℂ) ^ (-s)))⁻¹) (f₀ i s) := by
        intro i hi s hs
        dsimp only [f₀]
        rw [dif_pos hi]
        exact (Classical.choose_spec
          ((hArtin K L (V i) (ρ i) (hNontriv i hi) (hIrred i hi) (hNon1 i hi)).2
            (P₀ i) (hP₀ i hi))).2 s hs
      exact ⟨P₀, f₀, hP₀, hf₀_diff, hf₀_prod, hFact P₀ f₀ hP₀ hf₀_prod⟩
    · intro P f hP hfDiff hfProd
      rcases hERH K with ⟨Z_K, hDiffK, hEqK, _⟩
      rcases hERH L with ⟨Z_L, hDiffL, hEqL, hZerosL⟩
      have hZetaFact := hFact P f hP hfProd
      let D : ArtinLFactorizationDatum ι :=
        { Irr := Irr
          deg := fun i => Module.finrank ℂ (V i)
          Z_K := Z_K
          Z_L := Z_L
          L := f
          deg_pos := fun i hi => by
            have : Nontrivial (V i) := hNontriv i hi
            exact Module.finrank_pos
          diff_Z_K := hDiffK
          diff_Z_L := hDiffL
          diff_L := hfDiff
          factorization_gt_one := fun s hs => by
            rw [hEqL s hs, hZetaFact s hs, ← mul_assoc, ← hEqK s hs]
          erh_Z_L := hZerosL }
      refine ⟨?_, ?_, ?_, ?_⟩
      · intro f' hf'Diff hf'Prod i hi s
        exact entire_eq_of_eq_gt_one (hfDiff i hi) (hf'Diff i hi)
          (fun z hz => (hfProd i hi z hz).unique (hf'Prod i hi z hz)) s
      · intro i hi s hs h0
        exact artin_zero_loc D hi hs h0
      · intro i hi s hs1 h0
        have hre := artin_zero_loc D hi (by linarith : 0 < s.re) h0
        linarith
      · intro i hi β hβ1 _ h0
        have hre := artin_zero_loc D hi (by simp; linarith : 0 < ((β : ℂ)).re) h0
        simp at hre
        linarith
  · let L0 : ℂ → ℂ := fun s => (s - (1 / 2 + Complex.I)) * (s - (1 / 2 - Complex.I))
    have hL0_diff : Differentiable ℂ L0 := by
      exact (differentiable_id.sub (differentiable_const _)).mul
        (differentiable_id.sub (differentiable_const _))
    let D0 : ArtinLFactorizationDatum Unit :=
      { Irr := {()}
        deg := fun _ => 2
        Z_K := fun s => s - (1 / 2 : ℂ)
        Z_L := fun s => (s - (1 / 2 : ℂ)) * (L0 s) ^ 2
        L := fun _ => L0
        deg_pos := fun _ _ => by decide
        diff_Z_K := differentiable_id.sub (differentiable_const _)
        diff_Z_L := (differentiable_id.sub (differentiable_const _)).mul (hL0_diff.pow 2)
        diff_L := fun _ _ => hL0_diff
        factorization_gt_one := fun s _ => by simp
        erh_Z_L := fun s _ hz => by
          rcases mul_eq_zero.mp hz with h1 | h2
          · have hs_eq : s = (1 / 2 : ℂ) := sub_eq_zero.mp h1
            rw [hs_eq]; norm_num
          · have hL_zero : L0 s = 0 := sq_eq_zero_iff.mp h2
            rcases mul_eq_zero.mp hL_zero with h3 | h4
            · have hs_eq : s = 1 / 2 + Complex.I := sub_eq_zero.mp h3
              rw [hs_eq]; simp
            · have hs_eq : s = 1 / 2 - Complex.I := sub_eq_zero.mp h4
              rw [hs_eq]; simp }
    refine ⟨D0, Finset.mem_singleton_self (), rfl, ?_, ?_, ?_⟩
    · simp [D0, L0]
    · simp [D0, L0]
    · intro h1
      have hre := congrArg Complex.re h1
      simp [D0, L0, sq] at hre
      norm_num at hre

-- ============================================================================
-- Section 5: Shared SL₂ / GL₂ Algebra, Theorem 2 & Theorem 4
-- ============================================================================

private theorem sl2_det_two {R : Type*} [CommRing R]
    (g : Matrix.SpecialLinearGroup (Fin 2) R) :
    g.1 0 0 * g.1 1 1 - g.1 0 1 * g.1 1 0 = 1 := by
  have h := g.2
  rwa [Matrix.det_fin_two] at h

private theorem zmod_ringHom_eq {A : ℕ} {S : Type*} [Ring S] (f g : ZMod A →+* S) : f = g := by
  ext x
  rcases ZMod.intCast_surjective x with ⟨k, rfl⟩
  simp

private def sl2Mk {R : Type*} [CommRing R]
    (A : Matrix (Fin 2) (Fin 2) R) (hA : A.det = 1) :
    Matrix.SpecialLinearGroup (Fin 2) R :=
  ⟨A, hA⟩

@[simp] private theorem sl2Mk_val {R : Type*} [CommRing R]
    (A : Matrix (Fin 2) (Fin 2) R) (hA : A.det = 1) :
    (sl2Mk A hA).1 = A := rfl

@[simp] private theorem mat2_mul_apply {R : Type*} [Semiring R]
    (A B : Matrix (Fin 2) (Fin 2) R) (i j : Fin 2) :
    (A * B) i j = A i 0 * B 0 j + A i 1 * B 1 j := by
  rw [Matrix.mul_apply, Fin.sum_univ_two]

@[simp] private theorem sl2_mul_apply {R : Type*} [CommRing R]
    (A B : Matrix.SpecialLinearGroup (Fin 2) R) (i j : Fin 2) :
    (A * B).1 i j = A.1 i 0 * B.1 0 j + A.1 i 1 * B.1 1 j := by
  change (A.1 * B.1) i j = _
  exact mat2_mul_apply A.1 B.1 i j

@[simp] private theorem sl2_one_apply {R : Type*} [CommRing R] (i j : Fin 2) :
    (1 : Matrix.SpecialLinearGroup (Fin 2) R).1 i j = (1 : Matrix (Fin 2) (Fin 2) R) i j := rfl

@[simp] private theorem sl2_neg_apply {R : Type*} [CommRing R]
    (A : Matrix.SpecialLinearGroup (Fin 2) R) (i j : Fin 2) :
    (-A).1 i j = (-A.1) i j := rfl

private theorem sl2_map_apply {R S : Type*} [CommRing R] [CommRing S]
    (f : R →+* S) (g : Matrix.SpecialLinearGroup (Fin 2) R) (i j : Fin 2) :
    (Matrix.SpecialLinearGroup.map f g).1 i j = f (g.1 i j) := rfl

@[simp] private theorem sl2Transvection12_val {R : Type*} [CommRing R] (a : R) :
    (sl2Transvection12 a).1 = !![1, a; 0, 1] := rfl

@[simp] private theorem sl2Transvection21_val {R : Type*} [CommRing R] (b : R) :
    (sl2Transvection21 b).1 = !![1, 0; b, 1] := rfl

@[simp] private theorem sl2Diag_val {R : Type*} [CommRing R] (u : Rˣ) :
    (sl2Diag u).1 = !![(u : R), 0; 0, ((u⁻¹ : Rˣ) : R)] := rfl

@[simp] private theorem lieEmbedModPSq_val (p : ℕ) (a b c : ZMod p) :
    (lieEmbedModPSq p a b c).1 =
      !![1 + pLiftZMod p a, pLiftZMod p b; pLiftZMod p c, 1 - pLiftZMod p a] := rfl

private theorem modPSqToModP_apply (p : ℕ)
    (g : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2))) (i j : Fin 2) :
    (modPSqToModP p g).1 i j =
      (ZMod.castHom (dvd_pow_self p (by decide : 2 ≠ 0)) (ZMod p)) (g.1 i j) := rfl

private theorem modPPowToModP_apply (p n : ℕ) (hn : 1 ≤ n)
    (g : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n))) (i j : Fin 2) :
    (modPPowToModP p n hn g).1 i j =
      (ZMod.castHom (dvd_pow_self p (Nat.ne_of_gt (Nat.lt_of_lt_of_le Nat.zero_lt_one hn))) (ZMod p))
        (g.1 i j) := rfl

private theorem modPPowTransition_apply (p n m : ℕ) (hnm : n ≤ m)
    (g : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ m))) (i j : Fin 2) :
    (modPPowTransition p n m hnm g).1 i j =
      (ZMod.castHom (pow_dvd_pow p hnm) (ZMod (p ^ n))) (g.1 i j) := rfl

private def sl2InvMat {R : Type*} [CommRing R]
    (g : Matrix.SpecialLinearGroup (Fin 2) R) :
    Matrix.SpecialLinearGroup (Fin 2) R :=
  sl2Mk !![g.1 1 1, -g.1 0 1; -g.1 1 0, g.1 0 0] (by
    have hdet : g.1 0 0 * g.1 1 1 - g.1 0 1 * g.1 1 0 = 1 := by
      exact sl2_det_two g
    simp [Matrix.det_fin_two]
    linear_combination hdet)

@[simp] private theorem sl2InvMat_val {R : Type*} [CommRing R]
    (g : Matrix.SpecialLinearGroup (Fin 2) R) :
    (sl2InvMat g).1 = !![g.1 1 1, -g.1 0 1; -g.1 1 0, g.1 0 0] := rfl

private theorem sl2_inv_eq {R : Type*} [CommRing R]
    (g : Matrix.SpecialLinearGroup (Fin 2) R) :
    g⁻¹ = sl2InvMat g := by
  apply inv_eq_of_mul_eq_one_right
  have hdet : g.1 0 0 * g.1 1 1 - g.1 0 1 * g.1 1 0 = 1 := by
    exact sl2_det_two g
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;>
    first | (ring; done) | (linear_combination hdet; done) | (linear_combination -hdet; done)

private theorem sl2Transvection12_mul {R : Type*} [CommRing R] (a b : R) :
    sl2Transvection12 a * sl2Transvection12 b = sl2Transvection12 (a + b) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

private theorem sl2Transvection21_mul {R : Type*} [CommRing R] (a b : R) :
    sl2Transvection21 a * sl2Transvection21 b = sl2Transvection21 (a + b) := by
  ext i j; fin_cases i <;> fin_cases j <;> simp <;> ring

private theorem sl2Transvection12_inv {R : Type*} [CommRing R] (a : R) :
    (sl2Transvection12 a)⁻¹ = sl2Transvection12 (-a) := by
  apply inv_eq_of_mul_eq_one_right
  rw [sl2Transvection12_mul, add_neg_cancel]
  ext i j; fin_cases i <;> fin_cases j <;> simp

private theorem sl2Transvection21_inv {R : Type*} [CommRing R] (a : R) :
    (sl2Transvection21 a)⁻¹ = sl2Transvection21 (-a) := by
  apply inv_eq_of_mul_eq_one_right
  rw [sl2Transvection21_mul, add_neg_cancel]
  ext i j; fin_cases i <;> fin_cases j <;> simp

private theorem sl2Diag_inv {R : Type*} [CommRing R] (u : Rˣ) :
    (sl2Diag u)⁻¹ = sl2Diag (u⁻¹) := by
  apply inv_eq_of_mul_eq_one_right
  ext i j; fin_cases i <;> fin_cases j <;> simp

private def sl2Weyl (R : Type*) [CommRing R] :
    Matrix.SpecialLinearGroup (Fin 2) R :=
  sl2Mk !![0, 1; -1, 0] (by simp)

@[simp] private theorem sl2Weyl_val (R : Type*) [CommRing R] :
    (sl2Weyl R).1 = !![0, 1; -1, 0] := rfl

private theorem sl2Weyl_inv (R : Type*) [CommRing R] :
    (sl2Weyl R)⁻¹ = sl2Mk !![0, -1; 1, 0] (by simp) := by
  apply inv_eq_of_mul_eq_one_right
  ext i j; fin_cases i <;> fin_cases j <;> simp

private theorem mem_sl2Elem12 {R : Type*} [CommRing R] (a : R) :
    sl2Transvection12 a ∈ sl2ElemSubgroup R :=
  Subgroup.subset_closure (Or.inl ⟨a, rfl⟩)

private theorem mem_sl2Elem21 {R : Type*} [CommRing R] (b : R) :
    sl2Transvection21 b ∈ sl2ElemSubgroup R :=
  Subgroup.subset_closure (Or.inr ⟨b, rfl⟩)

private theorem mem_sl2Elem_of_c_ne_zero {F : Type*} [Field F]
    (g : Matrix.SpecialLinearGroup (Fin 2) F) (hc : g.1 1 0 ≠ 0) :
    g ∈ sl2ElemSubgroup F := by
  have hdet : g.1 0 0 * g.1 1 1 - g.1 0 1 * g.1 1 0 = 1 := by
    exact sl2_det_two g
  have hdecomp :
      g = sl2Transvection12 ((g.1 0 0 - 1) * (g.1 1 0)⁻¹) *
            sl2Transvection21 (g.1 1 0) *
            sl2Transvection12 ((g.1 1 1 - 1) * (g.1 1 0)⁻¹) := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp
    · field_simp [hc]; ring
    · field_simp [hc]; linear_combination -hdet
    · field_simp [hc]; ring
  rw [hdecomp]
  exact mul_mem (mul_mem (mem_sl2Elem12 _) (mem_sl2Elem21 _)) (mem_sl2Elem12 _)

private theorem sl2_field_elem_eq_top (F : Type*) [Field F] :
    sl2ElemSubgroup F = ⊤ := by
  rw [Subgroup.eq_top_iff']
  intro g
  by_cases hc : g.1 1 0 = 0
  · have hdet : g.1 0 0 * g.1 1 1 - g.1 0 1 * g.1 1 0 = 1 := by
      exact sl2_det_two g
    have ha : g.1 0 0 ≠ 0 := by
      intro ha0
      rw [ha0, hc] at hdet
      norm_num at hdet
    let g' : Matrix.SpecialLinearGroup (Fin 2) F := sl2Transvection21 (1 : F) * g
    have hg'_c : g'.1 1 0 ≠ 0 := by
      have hv : g'.1 1 0 = g.1 0 0 := by simp [g', hc]
      rw [hv]; exact ha
    have hg'_mem : g' ∈ sl2ElemSubgroup F := mem_sl2Elem_of_c_ne_zero g' hg'_c
    have hg_eq : g = (sl2Transvection21 (1 : F))⁻¹ * g' := by
      simp [g']
    rw [hg_eq]
    exact mul_mem (inv_mem (mem_sl2Elem21 _)) hg'_mem
  · exact mem_sl2Elem_of_c_ne_zero g hc

private theorem zmod_nat_ne_zero_of_lt {p k : ℕ} [NeZero p] (hk0 : 0 < k) (hkp : k < p) :
    ((k : ℕ) : ZMod p) ≠ 0 := by
  intro h0
  have hv := congrArg ZMod.val h0
  rw [ZMod.val_natCast, Nat.mod_eq_of_lt hkp, ZMod.val_zero] at hv
  omega

private theorem zmod_two_ne_zero {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p) :
    (2 : ZMod p) ≠ 0 := by
  haveI : NeZero p := ⟨Nat.ne_of_gt (by omega)⟩
  simpa using zmod_nat_ne_zero_of_lt (p := p) (k := 2) (by decide) (by omega)

private theorem zmod_three_ne_zero {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p) :
    (3 : ZMod p) ≠ 0 := by
  haveI : NeZero p := ⟨Nat.ne_of_gt (by omega)⟩
  simpa using zmod_nat_ne_zero_of_lt (p := p) (k := 3) (by decide) (by omega)

private theorem zmod_four_ne_zero {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p) :
    (4 : ZMod p) ≠ 0 := by
  haveI : NeZero p := ⟨Nat.ne_of_gt (by omega)⟩
  simpa using zmod_nat_ne_zero_of_lt (p := p) (k := 4) (by decide) (by omega)

private theorem sl2_diag_conj_transvection12 {R : Type*} [CommRing R] (u : Rˣ) (c : R) :
    sl2Diag u * sl2Transvection12 c * (sl2Diag u)⁻¹ =
      sl2Transvection12 (((u : R) ^ 2) * c) := by
  rw [sl2Diag_inv]
  ext i j
  fin_cases i <;> fin_cases j <;> simp
  ring

private theorem sl2_diag_comm_transvection12 {R : Type*} [CommRing R] (u : Rˣ) (x : R) :
    sl2Diag u * sl2Transvection12 x * (sl2Diag u)⁻¹ * (sl2Transvection12 x)⁻¹ =
      sl2Transvection12 (((u : R) ^ 2 - 1) * x) := by
  rw [sl2Diag_inv, sl2Transvection12_inv]
  ext i j
  fin_cases i <;> fin_cases j <;> simp
  ring

private theorem sl2_diag_comm_transvection21 {R : Type*} [CommRing R] (u : Rˣ) (y : R) :
    sl2Diag (u⁻¹) * sl2Transvection21 y * (sl2Diag (u⁻¹))⁻¹ * (sl2Transvection21 y)⁻¹ =
      sl2Transvection21 (((u : R) ^ 2 - 1) * y) := by
  rw [sl2Diag_inv, inv_inv, sl2Transvection21_inv]
  ext i j
  fin_cases i <;> fin_cases j <;> simp
  ring

private theorem sl2_modp_every_transvection_is_commutator {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p) :
    (∀ a : ZMod p, ∃ x y : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
      x * y * x⁻¹ * y⁻¹ = sl2Transvection12 a) ∧
    (∀ b : ZMod p, ∃ x y : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
      x * y * x⁻¹ * y⁻¹ = sl2Transvection21 b) := by
  have h2 : (2 : ZMod p) ≠ 0 := zmod_two_ne_zero hp5
  have h3 : (3 : ZMod p) ≠ 0 := zmod_three_ne_zero hp5
  let u : (ZMod p)ˣ := Units.mk0 (2 : ZMod p) h2
  have hu2 : ((u : ZMod p) ^ 2 - 1) = (3 : ZMod p) := by
    change (2 : ZMod p) ^ 2 - 1 = 3
    norm_num
  refine ⟨?_, ?_⟩
  · intro a
    refine ⟨sl2Diag u, sl2Transvection12 ((3 : ZMod p)⁻¹ * a), ?_⟩
    rw [sl2_diag_comm_transvection12, hu2]
    congr 1; field_simp [h3]
  · intro b
    refine ⟨sl2Diag (u⁻¹), sl2Transvection21 ((3 : ZMod p)⁻¹ * b), ?_⟩
    rw [sl2_diag_comm_transvection21, hu2]
    congr 1; field_simp [h3]

private theorem sl2_modp_normal_eq_top_of_transvection {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p)
    (N : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod p))) [hN : N.Normal]
    {c₀ : ZMod p} (hc₀ : c₀ ≠ 0) (hmem : sl2Transvection12 c₀ ∈ N) : N = ⊤ := by
  have h2 : (2 : ZMod p) ≠ 0 := zmod_two_ne_zero hp5
  have h_all12 : ∀ x : ZMod p, sl2Transvection12 x ∈ N := by
    intro x
    let y : ZMod p := x * c₀⁻¹
    have hyc : y * c₀ = x := by
      dsimp only [y]; field_simp [hc₀]
    by_cases hy1 : y = 1
    · have hx : x = c₀ := by rw [← hyc, hy1, one_mul]
      rw [hx]; exact hmem
    · by_cases hym1 : y = -1
      · have hx : x = -c₀ := by rw [← hyc, hym1, neg_one_mul]
        rw [hx, ← sl2Transvection12_inv]
        exact inv_mem hmem
      · have hu1_ne : (y + 1) * (2 : ZMod p)⁻¹ ≠ 0 :=
          mul_ne_zero (by intro h; apply hym1; linear_combination h) (inv_ne_zero h2)
        have hu2_ne : (y - 1) * (2 : ZMod p)⁻¹ ≠ 0 :=
          mul_ne_zero (by intro h; apply hy1; linear_combination h) (inv_ne_zero h2)
        let u₁ : (ZMod p)ˣ := Units.mk0 ((y + 1) * (2 : ZMod p)⁻¹) hu1_ne
        let u₂ : (ZMod p)ˣ := Units.mk0 ((y - 1) * (2 : ZMod p)⁻¹) hu2_ne
        have hconj1 : sl2Diag u₁ * sl2Transvection12 c₀ * (sl2Diag u₁)⁻¹ ∈ N :=
          hN.conj_mem _ hmem (sl2Diag u₁)
        have hconj2 : sl2Diag u₂ * (sl2Transvection12 c₀)⁻¹ * (sl2Diag u₂)⁻¹ ∈ N :=
          hN.conj_mem _ (inv_mem hmem) (sl2Diag u₂)
        have heq1 : sl2Diag u₁ * sl2Transvection12 c₀ * (sl2Diag u₁)⁻¹ =
            sl2Transvection12 (((u₁ : ZMod p) ^ 2) * c₀) :=
          sl2_diag_conj_transvection12 u₁ c₀
        have heq2 : sl2Diag u₂ * (sl2Transvection12 c₀)⁻¹ * (sl2Diag u₂)⁻¹ =
            sl2Transvection12 (-(((u₂ : ZMod p) ^ 2) * c₀)) := by
          rw [sl2Transvection12_inv, sl2_diag_conj_transvection12, mul_neg]
        rw [heq1] at hconj1
        rw [heq2] at hconj2
        have hprod := mul_mem hconj1 hconj2
        rw [sl2Transvection12_mul] at hprod
        have hdiff : ((u₁ : ZMod p) ^ 2) * c₀ + -(((u₂ : ZMod p) ^ 2) * c₀) = x := by
          simp only [u₁, u₂, Units.val_mk0]
          calc
            (((y + 1) * (2 : ZMod p)⁻¹) ^ 2) * c₀ + -((((y - 1) * (2 : ZMod p)⁻¹) ^ 2) * c₀)
              = (((y + 1) * (2 : ZMod p)⁻¹) ^ 2 - ((y - 1) * (2 : ZMod p)⁻¹) ^ 2) * c₀ := by ring
            _ = y * c₀ := by congr 1; field_simp [h2]; ring
            _ = x := hyc
        rwa [hdiff] at hprod
  have h_all21 : ∀ x : ZMod p, sl2Transvection21 x ∈ N := by
    intro x
    have hconj := hN.conj_mem _ (h_all12 (-x)) (sl2Weyl (ZMod p))
    have heq : sl2Weyl (ZMod p) * sl2Transvection12 (-x) * (sl2Weyl (ZMod p))⁻¹ =
        sl2Transvection21 x := by
      rw [sl2Weyl_inv]
      ext i j; fin_cases i <;> fin_cases j <;> simp
    rwa [heq] at hconj
  have hle : sl2ElemSubgroup (ZMod p) ≤ N := by
    rw [sl2ElemSubgroup, Subgroup.closure_le]
    intro g hg
    rcases hg with ⟨a, rfl⟩ | ⟨b, rfl⟩
    · exact h_all12 a
    · exact h_all21 b
  rw [sl2_field_elem_eq_top (ZMod p)] at hle
  exact top_unique hle

private theorem sl2_modp_upper_tri_yields_transvection {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p)
    (N : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod p))) [hN : N.Normal]
    {g₁ : Matrix.SpecialLinearGroup (Fin 2) (ZMod p)} (hg₁N : g₁ ∈ N)
    (hne1 : g₁ ≠ 1) (hnem1 : g₁ ≠ -1) (hc0 : g₁.1 1 0 = 0) :
    ∃ c₀ : ZMod p, c₀ ≠ 0 ∧ sl2Transvection12 c₀ ∈ N := by
  have h2 : (2 : ZMod p) ≠ 0 := zmod_two_ne_zero hp5
  let a : ZMod p := g₁.1 0 0
  let b : ZMod p := g₁.1 0 1
  let d : ZMod p := g₁.1 1 1
  have hdet : a * d = 1 := by
    have hd0 : a * d - b * g₁.1 1 0 = 1 := by exact sl2_det_two g₁
    rw [hc0, mul_zero, sub_zero] at hd0
    exact hd0
  by_cases ha1 : a = 1
  · have hd1 : d = 1 := by rw [ha1, one_mul] at hdet; exact hdet
    have hg_eq : g₁ = sl2Transvection12 b := by
      ext i j; fin_cases i <;> fin_cases j <;> simp [a, b, d, ha1, hd1, hc0]
    have hb : b ≠ 0 := by
      intro hb0
      apply hne1
      rw [hg_eq, hb0]
      ext i j; fin_cases i <;> fin_cases j <;> simp
    exact ⟨b, hb, hg_eq ▸ hg₁N⟩
  · by_cases ham1 : a = -1
    · have hdm1 : d = -1 := by
        have : (-1 : ZMod p) * d = 1 := by simpa [ham1] using hdet
        linear_combination -this
      have hb : b ≠ 0 := by
        intro hb0
        apply hnem1
        ext i j; fin_cases i <;> fin_cases j <;> simp [a, b, d, ham1, hdm1, hc0, hb0]
      have hsq_mem : g₁ * g₁ ∈ N := mul_mem hg₁N hg₁N
      have hsq_eq : g₁ * g₁ = sl2Transvection12 (-2 * b) := by
        ext i j; fin_cases i <;> fin_cases j <;> simp [a, b, d, ham1, hdm1, hc0]
        ring
      exact ⟨-2 * b, mul_ne_zero (neg_ne_zero.mpr h2) hb, hsq_eq ▸ hsq_mem⟩
    · have hcomm_mem :
          g₁ * (sl2Transvection12 1 * g₁⁻¹ * (sl2Transvection12 1)⁻¹) ∈ N :=
        mul_mem hg₁N (hN.conj_mem _ (inv_mem hg₁N) (sl2Transvection12 1))
      have hcomm_eq :
          g₁ * (sl2Transvection12 1 * g₁⁻¹ * (sl2Transvection12 1)⁻¹) =
            sl2Transvection12 (a ^ 2 - 1) := by
        rw [sl2_inv_eq g₁, sl2Transvection12_inv]
        ext i j
        fin_cases i <;> fin_cases j <;>
          simp [a, b, d, hc0] <;>
          first | (ring; done) | (linear_combination hdet; done) | (linear_combination -hdet; done) |
            (linear_combination 2 * hdet; done) | (linear_combination -2 * hdet; done)
      have ha2_ne : a ^ 2 - 1 ≠ 0 := by
        have hfac : a ^ 2 - 1 = (a - 1) * (a + 1) := by ring
        rw [hfac]
        exact mul_ne_zero (sub_ne_zero.mpr ha1)
          (by intro h; apply ham1; linear_combination h)
      exact ⟨a ^ 2 - 1, ha2_ne, hcomm_eq ▸ hcomm_mem⟩

private theorem sl2_modp_proj_simple {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p)
    (N : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod p))) [hN : N.Normal]
    (hWit : ∃ g₀ ∈ N, g₀ ≠ 1 ∧ g₀ ≠ -1) : N = ⊤ := by
  rcases hWit with ⟨g₀, hg₀N, hne1, hnem1⟩
  by_cases hc0 : g₀.1 1 0 = 0
  · rcases sl2_modp_upper_tri_yields_transvection hp5 N hg₀N hne1 hnem1 hc0 with ⟨c₀, hc₀, hmem⟩
    exact sl2_modp_normal_eq_top_of_transvection hp5 N hc₀ hmem
  · have h2 : (2 : ZMod p) ≠ 0 := zmod_two_ne_zero hp5
    have h3 : (3 : ZMod p) ≠ 0 := zmod_three_ne_zero hp5
    have h4 : (4 : ZMod p) ≠ 0 := zmod_four_ne_zero hp5
    have h_exist_tr : ∃ g_tr ∈ N, g_tr.1 1 0 ≠ 0 ∧ g_tr.1 0 0 + g_tr.1 1 1 ≠ 0 := by
      by_cases htr : g₀.1 0 0 + g₀.1 1 1 = 0
      · let c : ZMod p := g₀.1 1 0
        have hc : c ≠ 0 := hc0
        have hdet0 : g₀.1 0 0 * g₀.1 1 1 - g₀.1 0 1 * c = 1 := by
          exact sl2_det_two g₀
        let t : ZMod p := -g₀.1 0 0 * c⁻¹
        let h₀ := sl2Transvection12 t * g₀ * (sl2Transvection12 t)⁻¹
        have hh₀N : h₀ ∈ N := hN.conj_mem _ hg₀N (sl2Transvection12 t)
        have hh₀_mat : h₀ = sl2Mk !![0, -c⁻¹; c, 0] (by
            simp [Matrix.det_fin_two]; field_simp [hc]) := by
          have hd_eq : g₀.1 1 1 = -g₀.1 0 0 := by linear_combination htr
          have hdet0' : -(g₀.1 0 0) ^ 2 - g₀.1 0 1 * c = 1 := by
            rw [hd_eq] at hdet0; linear_combination hdet0
          dsimp only [h₀]
          rw [sl2Transvection12_inv]
          ext i j
          fin_cases i <;> fin_cases j <;> simp [t, c, hd_eq] <;>
            (try field_simp [hc]) <;>
            first | done | (ring; done) | (linear_combination hdet0'; done) | (linear_combination -hdet0'; done)
        let m := (sl2Transvection12 c⁻¹ * h₀ * (sl2Transvection12 c⁻¹)⁻¹) * h₀⁻¹
        have hmN : m ∈ N :=
          mul_mem (hN.conj_mem _ hh₀N (sl2Transvection12 c⁻¹)) (inv_mem hh₀N)
        have hm_mat : m = sl2Mk !![2, c⁻¹; c, 1] (by
            simp [Matrix.det_fin_two]; field_simp [hc]; ring) := by
          dsimp only [m]
          rw [sl2Transvection12_inv, hh₀_mat, sl2_inv_eq]
          ext i j
          fin_cases i <;> fin_cases j <;> simp <;> (try field_simp [hc]) <;> try ring
        refine ⟨m, hmN, ?_, ?_⟩
        · rw [hm_mat]; simpa using hc
        · rw [hm_mat]
          change (2 : ZMod p) + 1 ≠ 0
          simpa [show (2 : ZMod p) + 1 = 3 by norm_num] using h3
      · exact ⟨g₀, hg₀N, hc0, htr⟩
    rcases h_exist_tr with ⟨g_tr, hgtrN, hc1, hτ⟩
    let c₁ : ZMod p := g_tr.1 1 0
    have hc1' : c₁ ≠ 0 := hc1
    let τ : ZMod p := g_tr.1 0 0 + g_tr.1 1 1
    have hdet1 : g_tr.1 0 0 * g_tr.1 1 1 - g_tr.1 0 1 * c₁ = 1 := by
      exact sl2_det_two g_tr
    let t₁ : ZMod p := -g_tr.1 0 0 * c₁⁻¹
    let h := sl2Transvection12 t₁ * g_tr * (sl2Transvection12 t₁)⁻¹
    have hhN : h ∈ N := hN.conj_mem _ hgtrN (sl2Transvection12 t₁)
    have hh_mat : h = sl2Mk !![0, -c₁⁻¹; c₁, τ] (by
        simp [Matrix.det_fin_two, inv_mul_cancel₀ hc1']) := by
      dsimp only [h]
      rw [sl2Transvection12_inv]
      ext i j
      fin_cases i <;> fin_cases j <;> simp [t₁, c₁, τ] <;>
        (try field_simp [hc1', hc1]) <;>
        first | done | (ring; done) | (linear_combination hdet1; done) | (linear_combination -hdet1; done)
    let u₂ : (ZMod p)ˣ := Units.mk0 (2 : ZMod p) h2
    let k := (sl2Diag u₂ * h * (sl2Diag u₂)⁻¹) * h⁻¹
    have hkN : k ∈ N := mul_mem (hN.conj_mem _ hhN (sl2Diag u₂)) (inv_mem hhN)
    let r : ZMod p := ((4 : ZMod p)⁻¹ - 1) * c₁ * τ
    have hr_ne : r ≠ 0 := by
      have h4inv_sub : (4 : ZMod p)⁻¹ - 1 ≠ 0 := by
        intro h0
        have h14 : (1 : ZMod p) - 4 = 0 := by
          have hm := congrArg (fun z => z * (4 : ZMod p)) h0
          rw [sub_mul, inv_mul_cancel₀ h4, one_mul, zero_mul] at hm
          exact hm
        apply h3
        have h3eq : (3 : ZMod p) = 4 - 1 := by norm_num
        rw [h3eq]
        linear_combination -h14
      exact mul_ne_zero (mul_ne_zero h4inv_sub hc1') hτ
    have hk_mat : k = sl2Mk !![4, 0; r, (4 : ZMod p)⁻¹] (by
        simp [Matrix.det_fin_two, mul_inv_cancel₀ h4]) := by
      dsimp only [k]
      rw [sl2Diag_inv, hh_mat, sl2_inv_eq]
      have hu2_inv : ((u₂⁻¹ : (ZMod p)ˣ) : ZMod p) = (2 : ZMod p)⁻¹ := by
        apply eq_inv_of_mul_eq_one_left
        simpa [u₂] using Units.inv_mul u₂
      ext i j
      fin_cases i <;> fin_cases j <;> simp [u₂, hu2_inv, r] <;>
        (try field_simp [h2, h4, hc1', hc1]) <;> norm_num <;> try ring
    let g₁ := sl2Weyl (ZMod p) * k * (sl2Weyl (ZMod p))⁻¹
    have hg₁N : g₁ ∈ N := hN.conj_mem _ hkN (sl2Weyl (ZMod p))
    have hg₁_mat : g₁ = sl2Mk !![(4 : ZMod p)⁻¹, -r; 0, 4] (by
        simp [Matrix.det_fin_two, inv_mul_cancel₀ h4]) := by
      dsimp only [g₁]
      rw [hk_mat, sl2Weyl_inv]
      ext i j; fin_cases i <;> fin_cases j <;> simp
    have hg₁_c0 : g₁.1 1 0 = 0 := by rw [hg₁_mat]; simp
    have hg₁_ne1 : g₁ ≠ 1 := by
      intro h1
      have hv := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod p) => M.1 0 1) h1
      rw [hg₁_mat] at hv
      simp at hv
      exact hr_ne hv
    have hg₁_nem1 : g₁ ≠ -1 := by
      intro hm1
      have hv := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod p) => M.1 0 1) hm1
      rw [hg₁_mat] at hv
      simp at hv
      exact hr_ne hv
    rcases sl2_modp_upper_tri_yields_transvection hp5 N hg₁N hg₁_ne1 hg₁_nem1 hg₁_c0 with
      ⟨c₀, hc₀, hmem⟩
    exact sl2_modp_normal_eq_top_of_transvection hp5 N hc₀ hmem

-- Congruence arithmetic in `ZMod (p ^ n)` & Nilpotent-Order-4 Binomial Lemma

private theorem two_mul_choose_two (m : ℕ) : 2 * m.choose 2 = m * (m - 1) := by
  induction m with
  | zero => rfl
  | succ m ih =>
    cases m with
    | zero => rfl
    | succ m =>
      have ih' : 2 * (m + 1).choose 2 = (m + 1) * m := ih
      have hc : (m + 2).choose 2 = (m + 1) + (m + 1).choose 2 := by
        simpa [Nat.choose_one_right] using Nat.choose_succ_succ (m + 1) 1
      change 2 * (m + 2).choose 2 = (m + 2) * (m + 1)
      rw [hc]
      linear_combination ih'

private theorem six_mul_choose_three (m : ℕ) : 6 * m.choose 3 = m * (m - 1) * (m - 2) := by
  induction m with
  | zero => rfl
  | succ m ih =>
    cases m with
    | zero => rfl
    | succ m =>
      cases m with
      | zero => rfl
      | succ m =>
        have h2 : 2 * (m + 2).choose 2 = (m + 2) * (m + 1) := two_mul_choose_two (m + 2)
        have ih' : 6 * (m + 2).choose 3 = (m + 2) * (m + 1) * m := ih
        have hc : (m + 3).choose 3 = (m + 2).choose 2 + (m + 2).choose 3 :=
          Nat.choose_succ_succ (m + 2) 2
        change 6 * (m + 3).choose 3 = (m + 3) * (m + 2) * (m + 1)
        rw [hc]
        linear_combination 3 * h2 + ih'

private theorem prime_dvd_choose_two_three {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p) :
    p ∣ p.choose 2 ∧ p ∣ p.choose 3 := by
  haveI : NeZero p := ⟨Nat.ne_of_gt (by omega)⟩
  have h2 : (2 : ZMod p) ≠ 0 := zmod_two_ne_zero hp5
  have h3 : (3 : ZMod p) ≠ 0 := zmod_three_ne_zero hp5
  have h6 : (6 : ZMod p) ≠ 0 := by
    have : (6 : ZMod p) = (2 : ZMod p) * (3 : ZMod p) := by norm_num
    rw [this]; exact mul_ne_zero h2 h3
  refine ⟨?_, ?_⟩
  · have hc2 : ((2 * p.choose 2 : ℕ) : ZMod p) = ((p * (p - 1) : ℕ) : ZMod p) :=
      congrArg Nat.cast (two_mul_choose_two p)
    push_cast at hc2
    rw [ZMod.natCast_self p, zero_mul] at hc2
    have h0 : ((p.choose 2 : ℕ) : ZMod p) = 0 := (mul_eq_zero.mp hc2).resolve_left h2
    have hv := congrArg ZMod.val h0
    rw [ZMod.val_natCast, ZMod.val_zero] at hv
    exact Nat.dvd_of_mod_eq_zero hv
  · have hc3 : ((6 * p.choose 3 : ℕ) : ZMod p) = ((p * (p - 1) * (p - 2) : ℕ) : ZMod p) :=
      congrArg Nat.cast (six_mul_choose_three p)
    push_cast at hc3
    rw [ZMod.natCast_self p, zero_mul, zero_mul] at hc3
    have h0 : ((p.choose 3 : ℕ) : ZMod p) = 0 := (mul_eq_zero.mp hc3).resolve_left h6
    have hv := congrArg ZMod.val h0
    rw [ZMod.val_natCast, ZMod.val_zero] at hv
    exact Nat.dvd_of_mod_eq_zero hv

private theorem one_add_pow_of_pow_four_zero {A : Type*} [Ring A] (N : A) (hN4 : N ^ 4 = 0)
    (m : ℕ) :
    (1 + N) ^ m = 1 + (m : A) * N + (m.choose 2 : A) * N ^ 2 + (m.choose 3 : A) * N ^ 3 := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [pow_succ, ih]
    have hc2 : ((m + 1).choose 2 : A) = (m : A) + (m.choose 2 : A) := by
      have : (m + 1).choose 2 = m.choose 1 + m.choose 2 := Nat.choose_succ_succ m 1
      rw [this, Nat.choose_one_right]; push_cast; ring
    have hc3 : ((m + 1).choose 3 : A) = (m.choose 2 : A) + (m.choose 3 : A) := by
      have : (m + 1).choose 3 = m.choose 2 + m.choose 3 := Nat.choose_succ_succ m 2
      rw [this]; push_cast; ring
    rw [hc2, hc3]
    push_cast
    calc
      (1 + (m : A) * N + (m.choose 2 : A) * N ^ 2 + (m.choose 3 : A) * N ^ 3) * (1 + N)
        = 1 + ((m : A) + 1) * N + ((m : A) + (m.choose 2 : A)) * N ^ 2 +
            ((m.choose 2 : A) + (m.choose 3 : A)) * N ^ 3 + (m.choose 3 : A) * (N ^ 3 * N) := by
            noncomm_ring
      _ = 1 + ((m : A) + 1) * N + ((m : A) + (m.choose 2 : A)) * N ^ 2 +
            ((m.choose 2 : A) + (m.choose 3 : A)) * N ^ 3 := by
            have h4 : N ^ 3 * N = 0 := by rw [← pow_succ, hN4]
            rw [h4, mul_zero, add_zero]

private theorem mat2_natCast_mul {R : Type*} [CommRing R] (m : ℕ)
    (M : Matrix (Fin 2) (Fin 2) R) :
    (m : Matrix (Fin 2) (Fin 2) R) * M = (m : R) • M := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [Matrix.natCast_apply]

private theorem zmod_ppow_zero_of_le (p M N : ℕ) (hMN : M ≤ N) :
    ((p ^ N : ℕ) : ZMod (p ^ M)) = 0 := by
  have hsplit : p ^ N = p ^ M * p ^ (N - M) := by
    rw [← pow_add, Nat.add_sub_of_le hMN]
  rw [hsplit, Nat.cast_mul, ZMod.natCast_self (p ^ M), zero_mul]

private theorem pLiftZMod_int_eq {p : ℕ} [NeZero p] (m : ℤ) (x : ZMod p)
    (hm : (m : ZMod p) = x) :
    (p : ZMod (p ^ 2)) * (m : ZMod (p ^ 2)) = pLiftZMod p x := by
  have hx : (x.val : ZMod p) = x := ZMod.natCast_zmod_val x
  have hdiff0 : (((m - (x.val : ℤ)) : ℤ) : ZMod p) = 0 := by
    push_cast; rw [hm, hx, sub_self]
  have hdvd : (p : ℤ) ∣ (m - (x.val : ℤ)) :=
    (ZMod.intCast_zmod_eq_zero_iff_dvd (m - (x.val : ℤ)) p).mp hdiff0
  rcases hdvd with ⟨q, hq⟩
  have hm_eq : m = (x.val : ℤ) + (p : ℤ) * q := by linarith
  have hp2 : ((p : ZMod (p ^ 2)) ^ 2) = 0 := by
    simpa [sq] using zmod_ppow_zero_of_le p 2 2 (le_refl 2)
  rw [hm_eq]
  unfold pLiftZMod
  push_cast
  calc
    (p : ZMod (p ^ 2)) * ((x.val : ZMod (p ^ 2)) + (p : ZMod (p ^ 2)) * (q : ZMod (p ^ 2)))
      = (p : ZMod (p ^ 2)) * (x.val : ZMod (p ^ 2)) +
          ((p : ZMod (p ^ 2)) ^ 2) * (q : ZMod (p ^ 2)) := by ring
    _ = (p : ZMod (p ^ 2)) * (x.val : ZMod (p ^ 2)) := by rw [hp2]; ring

private theorem pLiftZMod_zero (p : ℕ) [NeZero p] : pLiftZMod p 0 = 0 := by
  have := pLiftZMod_int_eq (p := p) 0 0 (by simp)
  simpa using this.symm

private theorem pLiftZMod_one (p : ℕ) [NeZero p] : pLiftZMod p 1 = (p : ZMod (p ^ 2)) := by
  have := pLiftZMod_int_eq (p := p) 1 1 (by simp)
  simpa using this.symm

private theorem pLiftZMod_add {p : ℕ} [NeZero p] (x y : ZMod p) :
    pLiftZMod p (x + y) = pLiftZMod p x + pLiftZMod p y := by
  have hx : (x.val : ZMod p) = x := ZMod.natCast_zmod_val x
  have hy : (y.val : ZMod p) = y := ZMod.natCast_zmod_val y
  have h := pLiftZMod_int_eq (p := p) ((x.val : ℤ) + (y.val : ℤ)) (x + y) (by push_cast; rw [hx, hy])
  rw [← h]
  unfold pLiftZMod
  push_cast; ring

private theorem pLiftZMod_neg {p : ℕ} [NeZero p] (x : ZMod p) :
    pLiftZMod p (-x) = -pLiftZMod p x := by
  have hx : (x.val : ZMod p) = x := ZMod.natCast_zmod_val x
  have h := pLiftZMod_int_eq (p := p) (-(x.val : ℤ)) (-x) (by push_cast; rw [hx])
  rw [← h]
  unfold pLiftZMod
  push_cast; ring

private theorem pLiftZMod_mul_cast {p : ℕ} [NeZero p] (z : ZMod (p ^ 2)) (x : ZMod p) :
    z * pLiftZMod p x =
      pLiftZMod p (((ZMod.castHom (dvd_pow_self p (by decide : 2 ≠ 0)) (ZMod p)) z) * x) := by
  haveI : NeZero (p ^ 2) := ⟨pow_ne_zero 2 (NeZero.ne p)⟩
  have hz : ((z.val : ℕ) : ZMod (p ^ 2)) = z := ZMod.natCast_zmod_val z
  have hz_modp : (z.val : ZMod p) =
      (ZMod.castHom (dvd_pow_self p (by decide : 2 ≠ 0)) (ZMod p)) z := by
    conv_rhs => rw [← hz]
    simp
  have hx : (x.val : ZMod p) = x := ZMod.natCast_zmod_val x
  have h := pLiftZMod_int_eq (p := p) ((z.val : ℤ) * (x.val : ℤ))
    (((ZMod.castHom (dvd_pow_self p (by decide : 2 ≠ 0)) (ZMod p)) z) * x)
    (by push_cast; rw [hz_modp, hx])
  rw [← h]
  conv_lhs => rw [← hz]
  unfold pLiftZMod
  push_cast; ring

private theorem pLiftZMod_mul_pLiftZMod {p : ℕ} (x y : ZMod p) :
    pLiftZMod p x * pLiftZMod p y = 0 := by
  have hp2 : ((p : ZMod (p ^ 2)) ^ 2) = 0 := by
    simpa [sq] using zmod_ppow_zero_of_le p 2 2 (le_refl 2)
  unfold pLiftZMod
  calc
    ((p : ZMod (p ^ 2)) * (x.val : ZMod (p ^ 2))) * ((p : ZMod (p ^ 2)) * (y.val : ZMod (p ^ 2)))
      = ((p : ZMod (p ^ 2)) ^ 2) * ((x.val : ZMod (p ^ 2)) * (y.val : ZMod (p ^ 2))) := by ring
    _ = 0 := by rw [hp2, zero_mul]

private theorem pLiftZMod_injective {p : ℕ} (hp0 : 0 < p) :
    Function.Injective (pLiftZMod p) := by
  haveI : NeZero p := ⟨Nat.ne_of_gt hp0⟩
  haveI : NeZero (p ^ 2) := ⟨Nat.ne_of_gt (pow_pos hp0 2)⟩
  intro x y hxy
  have hsub : pLiftZMod p (x - y) = 0 := by
    rw [sub_eq_add_neg, pLiftZMod_add, pLiftZMod_neg, hxy, add_neg_cancel]
  have hcast : (((p * (x - y).val : ℕ) : ZMod (p ^ 2))) = 0 := by
    simpa [pLiftZMod] using hsub
  have hlt : p * (x - y).val < p ^ 2 := by
    rw [sq]
    exact Nat.mul_lt_mul_of_pos_left (ZMod.val_lt (x - y)) hp0
  have hv := congrArg ZMod.val hcast
  rw [ZMod.val_natCast, Nat.mod_eq_of_lt hlt, ZMod.val_zero] at hv
  have hval0 : (x - y).val = 0 := (Nat.mul_eq_zero.mp hv).resolve_left (Nat.ne_of_gt hp0)
  have hxy0 : x - y = 0 := by
    rw [← ZMod.natCast_zmod_val (x - y), hval0]; simp
  exact sub_eq_zero.mp hxy0

private theorem zmod_ker_step_decomp {p n : ℕ} (hp0 : 0 < p) (hn : 1 ≤ n)
    (x : ZMod (p ^ (n + 1)))
    (hx : (ZMod.castHom (pow_dvd_pow p (Nat.le_succ n)) (ZMod (p ^ n))) x = 0) :
    ∃ q : ℕ, q < p ∧ x = ((p ^ n : ℕ) : ZMod (p ^ (n + 1))) * ((q : ℕ) : ZMod (p ^ (n + 1))) := by
  haveI : NeZero (p ^ n) := ⟨Nat.ne_of_gt (pow_pos hp0 n)⟩
  haveI : NeZero (p ^ (n + 1)) := ⟨Nat.ne_of_gt (pow_pos hp0 (n + 1))⟩
  have hval_cast : ((x.val : ℕ) : ZMod (p ^ n)) = 0 := by
    have h1 : ((x.val : ℕ) : ZMod (p ^ (n + 1))) = x := ZMod.natCast_zmod_val x
    have h2 := congrArg (ZMod.castHom (pow_dvd_pow p (Nat.le_succ n)) (ZMod (p ^ n))) h1
    rw [map_natCast, hx] at h2
    exact h2
  have hv := congrArg ZMod.val hval_cast
  rw [ZMod.val_natCast, ZMod.val_zero] at hv
  rcases Nat.dvd_of_mod_eq_zero hv with ⟨q, hq⟩
  have hlt_pow : x.val < p ^ n * p := by
    simpa [pow_succ] using ZMod.val_lt x
  rw [hq] at hlt_pow
  have hqp : q < p := Nat.lt_of_mul_lt_mul_left hlt_pow
  refine ⟨q, hqp, ?_⟩
  conv_lhs => rw [← ZMod.natCast_zmod_val x, hq]
  push_cast; rfl

private theorem lieEmbedModPSq_add_hom {p : ℕ} [NeZero p] (a₁ b₁ c₁ a₂ b₂ c₂ : ZMod p) :
    lieEmbedModPSq p (a₁ + a₂) (b₁ + b₂) (c₁ + c₂) =
      lieEmbedModPSq p a₁ b₁ c₁ * lieEmbedModPSq p a₂ b₂ c₂ := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [pLiftZMod_add, mul_add, add_mul, sub_eq_add_neg, pLiftZMod_mul_pLiftZMod] <;> ring

private theorem lieEmbedModPSq_mem_ker {p : ℕ} [NeZero p] (a b c : ZMod p) :
    lieEmbedModPSq p a b c ∈ sl2CongruenceKernel p := by
  change modPSqToModP p (lieEmbedModPSq p a b c) = 1
  ext i j
  rw [modPSqToModP_apply]
  fin_cases i <;> fin_cases j <;>
    simp [-ZMod.castHom_apply, pLiftZMod, ZMod.natCast_self]

private theorem lieEmbedModPSq_surj_unique {p : ℕ} (hp0 : 0 < p) :
    ∀ k ∈ sl2CongruenceKernel p,
      ∃! t : ZMod p × ZMod p × ZMod p, lieEmbedModPSq p t.1 t.2.1 t.2.2 = k := by
  haveI : NeZero p := ⟨Nat.ne_of_gt hp0⟩
  haveI : NeZero (p ^ 2) := ⟨Nat.ne_of_gt (pow_pos hp0 2)⟩
  intro k hk
  change modPSqToModP p k = 1 at hk
  let φ := ZMod.castHom (pow_dvd_pow p (Nat.le_succ 1)) (ZMod (p ^ 1))
  have hcast_eq : ∀ z : ZMod (p ^ 2),
      φ z = 0 ↔ (ZMod.castHom (dvd_pow_self p (by decide : 2 ≠ 0)) (ZMod p)) z = 0 := by
    intro z
    have hval : ((z.val : ℕ) : ZMod (p ^ 2)) = z := ZMod.natCast_zmod_val z
    conv_lhs => rw [← hval, map_natCast]
    conv_rhs => rw [← hval, map_natCast]
    rw [ZMod.natCast_eq_zero_iff, ZMod.natCast_eq_zero_iff, pow_one]
  have hk00 : φ (k.1 0 0 - 1) = 0 := by
    rw [hcast_eq, map_sub, map_one]
    have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod p) => M.1 0 0) hk
    rw [modPSqToModP_apply, sl2_one_apply] at h
    simp only [Matrix.one_apply_eq] at h
    exact sub_eq_zero.mpr h
  have hk01 : φ (k.1 0 1) = 0 := by
    rw [hcast_eq]
    have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod p) => M.1 0 1) hk
    rw [modPSqToModP_apply, sl2_one_apply] at h
    simpa only [Matrix.one_apply_ne (by decide : (0 : Fin 2) ≠ 1)] using h
  have hk10 : φ (k.1 1 0) = 0 := by
    rw [hcast_eq]
    have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod p) => M.1 1 0) hk
    rw [modPSqToModP_apply, sl2_one_apply] at h
    simpa only [Matrix.one_apply_ne (by decide : (1 : Fin 2) ≠ 0)] using h
  have hk11 : φ (k.1 1 1 - 1) = 0 := by
    rw [hcast_eq, map_sub, map_one]
    have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod p) => M.1 1 1) hk
    rw [modPSqToModP_apply, sl2_one_apply] at h
    simp only [Matrix.one_apply_eq] at h
    exact sub_eq_zero.mpr h
  rcases zmod_ker_step_decomp hp0 (le_refl 1) (k.1 0 0 - 1) hk00 with ⟨qa, hqa, hka⟩
  rcases zmod_ker_step_decomp hp0 (le_refl 1) (k.1 0 1) hk01 with ⟨qb, hqb, hkb⟩
  rcases zmod_ker_step_decomp hp0 (le_refl 1) (k.1 1 0) hk10 with ⟨qc, hqc, hkc⟩
  rcases zmod_ker_step_decomp hp0 (le_refl 1) (k.1 1 1 - 1) hk11 with ⟨qd, hqd, hkd⟩
  let a : ZMod p := (qa : ZMod p)
  let b : ZMod p := (qb : ZMod p)
  let c : ZMod p := (qc : ZMod p)
  let d : ZMod p := (qd : ZMod p)
  have ha_lift : pLiftZMod p a = k.1 0 0 - 1 := by
    unfold pLiftZMod
    have hv : a.val = qa := by simp [a, ZMod.val_natCast, Nat.mod_eq_of_lt hqa]
    rw [hv]; simpa [pow_one] using hka.symm
  have hb_lift : pLiftZMod p b = k.1 0 1 := by
    unfold pLiftZMod
    have hv : b.val = qb := by simp [b, ZMod.val_natCast, Nat.mod_eq_of_lt hqb]
    rw [hv]; simpa [pow_one] using hkb.symm
  have hc_lift : pLiftZMod p c = k.1 1 0 := by
    unfold pLiftZMod
    have hv : c.val = qc := by simp [c, ZMod.val_natCast, Nat.mod_eq_of_lt hqc]
    rw [hv]; simpa [pow_one] using hkc.symm
  have hd_lift : pLiftZMod p d = k.1 1 1 - 1 := by
    unfold pLiftZMod
    have hv : d.val = qd := by simp [d, ZMod.val_natCast, Nat.mod_eq_of_lt hqd]
    rw [hv]; simpa [pow_one] using hkd.symm
  have hk00_eq : k.1 0 0 = 1 + pLiftZMod p a := by linear_combination -ha_lift
  have hk11_eq : k.1 1 1 = 1 + pLiftZMod p d := by linear_combination -hd_lift
  have hdet_k : k.1 0 0 * k.1 1 1 - k.1 0 1 * k.1 1 0 = 1 := by
    exact sl2_det_two k
  rw [hk00_eq, hk11_eq, ← hb_lift, ← hc_lift] at hdet_k
  have had_zero : pLiftZMod p (a + d) = 0 := by
    rw [pLiftZMod_add]
    have hmul0 := pLiftZMod_mul_pLiftZMod a d
    have hbc0 := pLiftZMod_mul_pLiftZMod b c
    linear_combination hdet_k - hmul0 + hbc0
  have hd_neg : d = -a := by
    have h0 : a + d = 0 := pLiftZMod_injective hp0 (by rwa [pLiftZMod_zero])
    linear_combination h0
  have hex : lieEmbedModPSq p a b c = k := by
    ext i j
    fin_cases i <;> fin_cases j <;> simp [hk00_eq, hk11_eq, hb_lift, hc_lift, hd_neg, pLiftZMod_neg, sub_eq_add_neg]
  refine ⟨(a, b, c), hex, ?_⟩
  rintro ⟨a', b', c'⟩ heq
  rw [← hex] at heq
  have ha_eq : a' = a := pLiftZMod_injective hp0 (by
    have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2)) => M.1 0 0) heq
    simp at h; exact h)
  have hb_eq : b' = b := pLiftZMod_injective hp0 (by
    have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2)) => M.1 0 1) heq
    simpa using h)
  have hc_eq : c' = c := pLiftZMod_injective hp0 (by
    have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2)) => M.1 1 0) heq
    simpa using h)
  simp [ha_eq, hb_eq, hc_eq]

private theorem lift_transvection12_pow_p {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p)
    (g : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2)))
    (hg : modPSqToModP p g = sl2Transvection12 1) :
    g ^ p = lieEmbedModPSq p 0 1 0 := by
  have hp0 : 0 < p := by omega
  haveI : NeZero p := ⟨Nat.ne_of_gt hp0⟩
  have hk_ker : (sl2Transvection12 (1 : ZMod (p ^ 2)))⁻¹ * g ∈ sl2CongruenceKernel p := by
    change modPSqToModP p ((sl2Transvection12 (1 : ZMod (p ^ 2)))⁻¹ * g) = 1
    rw [map_mul, map_inv, hg]
    have hmap12 : modPSqToModP p (sl2Transvection12 (1 : ZMod (p ^ 2))) = sl2Transvection12 1 := by
      ext i j; rw [modPSqToModP_apply]; fin_cases i <;> fin_cases j <;> simp [-ZMod.castHom_apply]
    rw [hmap12, inv_mul_cancel]
  rcases (lieEmbedModPSq_surj_unique hp0 _ hk_ker).exists with ⟨⟨a, b, c⟩, habc⟩
  have hg_eq : g = sl2Transvection12 (1 : ZMod (p ^ 2)) * lieEmbedModPSq p a b c := by
    rw [habc]; simp
  let N : Matrix (Fin 2) (Fin 2) (ZMod (p ^ 2)) :=
    !![pLiftZMod p a + pLiftZMod p c, 1 + pLiftZMod p b - pLiftZMod p a;
       pLiftZMod p c, -pLiftZMod p a]
  have hg_mat : g.1 = 1 + N := by
    rw [hg_eq]
    ext i j; fin_cases i <;> fin_cases j <;> simp [N] <;> ring
  have hN2_mul : N * N = !![pLiftZMod p c, pLiftZMod p c; 0, pLiftZMod p c] := by
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [N, add_mul, mul_add, sub_mul, mul_sub, neg_mul, mul_neg,
        sub_eq_add_neg, pLiftZMod_mul_pLiftZMod] <;> try ring
  have hN2 : N ^ 2 = !![pLiftZMod p c, pLiftZMod p c; 0, pLiftZMod p c] :=
    (sq N).trans hN2_mul
  have hN3 : N ^ 3 = !![0, pLiftZMod p c; 0, 0] := by
    have hmul3 : !![pLiftZMod p c, pLiftZMod p c; (0 : ZMod (p ^ 2)), pLiftZMod p c] * N =
        !![0, pLiftZMod p c; 0, 0] := by
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [N, add_mul, mul_add, sub_mul, mul_sub, neg_mul, mul_neg,
          sub_eq_add_neg, pLiftZMod_mul_pLiftZMod] <;> try ring
    exact (pow_succ N 2).trans ((congrArg (· * N) hN2).trans hmul3)
  have hN4 : N ^ 4 = 0 := by
    have hmul4 : !![0, pLiftZMod p c; (0 : ZMod (p ^ 2)), 0] * N = 0 := by
      ext i j
      fin_cases i <;> fin_cases j <;> simp [N, pLiftZMod_mul_pLiftZMod]
    exact (pow_succ N 3).trans ((congrArg (· * N) hN3).trans hmul4)
  have hpow : (g ^ p).1 = (1 + N) ^ p := by
    rw [Matrix.SpecialLinearGroup.coe_pow, hg_mat]
  rw [one_add_pow_of_pow_four_zero N hN4 p] at hpow
  simp only [mat2_natCast_mul] at hpow
  rcases prime_dvd_choose_two_three hp5 with ⟨⟨q₂, hq₂⟩, ⟨q₃, hq₃⟩⟩
  have hp2_zero : ((p : ZMod (p ^ 2)) ^ 2) = 0 := by
    simpa [sq] using zmod_ppow_zero_of_le p 2 2 (le_refl 2)
  have hp_mul_pLift : ∀ x : ZMod p, (p : ZMod (p ^ 2)) * pLiftZMod p x = 0 := by
    intro x
    unfold pLiftZMod
    calc
      (p : ZMod (p ^ 2)) * ((p : ZMod (p ^ 2)) * (x.val : ZMod (p ^ 2)))
        = ((p : ZMod (p ^ 2)) ^ 2) * (x.val : ZMod (p ^ 2)) := by ring
      _ = 0 := by rw [hp2_zero, zero_mul]
  have hterm2 : ((p.choose 2 : ℕ) : ZMod (p ^ 2)) • N ^ 2 = 0 := by
    rw [hq₂, hN2]
    ext i j
    fin_cases i <;> fin_cases j <;> simp <;>
      linear_combination (q₂ : ZMod (p ^ 2)) * hp_mul_pLift c
  have hterm3 : ((p.choose 3 : ℕ) : ZMod (p ^ 2)) • N ^ 3 = 0 := by
    rw [hq₃, hN3]
    ext i j
    fin_cases i <;> fin_cases j <;> simp <;>
      linear_combination (q₃ : ZMod (p ^ 2)) * hp_mul_pLift c
  rw [hterm2, hterm3, add_zero, add_zero] at hpow
  ext i j
  have hentry := congrFun (congrFun hpow i) j
  rw [hentry]
  fin_cases i <;> fin_cases j <;>
    simp [N, pLiftZMod_zero, pLiftZMod_one, mul_add, sub_eq_add_neg, hp_mul_pLift]

private theorem lift_transvection21_pow_p {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p)
    (g : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2)))
    (hg : modPSqToModP p g = sl2Transvection21 1) :
    g ^ p = lieEmbedModPSq p 0 0 1 := by
  haveI : NeZero p := ⟨Nat.ne_of_gt (by omega)⟩
  let w := sl2Weyl (ZMod (p ^ 2))
  let g' := w * g⁻¹ * w⁻¹
  have hg'_mod : modPSqToModP p g' = sl2Transvection12 1 := by
    dsimp only [g']
    rw [map_mul, map_mul, map_inv, map_inv, hg, sl2Transvection21_inv]
    have hw_map : modPSqToModP p w = sl2Weyl (ZMod p) := by
      ext i j; rw [modPSqToModP_apply]; fin_cases i <;> fin_cases j <;> simp [w, -ZMod.castHom_apply]
    rw [hw_map, sl2Weyl_inv]
    ext i j; fin_cases i <;> fin_cases j <;> simp
  have hpow' : g' ^ p = lieEmbedModPSq p 0 1 0 := lift_transvection12_pow_p hp5 g' hg'_mod
  have hconj_pow : g' ^ p = w * (g ^ p)⁻¹ * w⁻¹ := by
    have h1 : ∀ m : ℕ, (w * g⁻¹ * w⁻¹) ^ m = w * (g⁻¹ ^ m) * w⁻¹ := by
      intro m
      induction m with
      | zero => simp
      | succ m ih =>
        rw [pow_succ (w * g⁻¹ * w⁻¹) m, ih, pow_succ g⁻¹ m]
        group
    dsimp only [g']
    rw [h1 p, inv_pow]
  rw [hconj_pow] at hpow'
  have hgp_inv : (g ^ p)⁻¹ = w⁻¹ * lieEmbedModPSq p 0 1 0 * w := by
    calc
      (g ^ p)⁻¹ = w⁻¹ * (w * (g ^ p)⁻¹ * w⁻¹) * w := by group
      _ = w⁻¹ * lieEmbedModPSq p 0 1 0 * w := by rw [hpow']
  have hgp : g ^ p = (w⁻¹ * lieEmbedModPSq p 0 1 0 * w)⁻¹ := by
    rw [← hgp_inv, inv_inv]
  rw [hgp]
  have hmat : w⁻¹ * lieEmbedModPSq p 0 1 0 * w = lieEmbedModPSq p 0 0 (-1) := by
    dsimp only [w]
    rw [sl2Weyl_inv]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [pLiftZMod_zero, pLiftZMod_neg]
  rw [hmat]
  apply inv_eq_of_mul_eq_one_right
  rw [← lieEmbedModPSq_add_hom]
  simp only [add_zero, neg_add_cancel]
  ext i j; fin_cases i <;> fin_cases j <;> simp [pLiftZMod_zero]

private theorem sl2_mod_psq_frattini {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p)
    (H : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 2))))
    (hSurj : Function.Surjective (fun h : H => modPSqToModP p h.1)) : H = ⊤ := by
  have hp0 : 0 < p := by omega
  haveI : NeZero p := ⟨Nat.ne_of_gt hp0⟩
  rcases hSurj (sl2Transvection12 1) with ⟨⟨g₁₂, hg₁₂H⟩, hg₁₂⟩
  rcases hSurj (sl2Transvection21 1) with ⟨⟨g₂₁, hg₂₁H⟩, hg₂₁⟩
  have he₁₂H : lieEmbedModPSq p 0 1 0 ∈ H := by
    dsimp only at hg₁₂
    rw [← lift_transvection12_pow_p hp5 g₁₂ hg₁₂]
    exact pow_mem hg₁₂H p
  have he₂₁H : lieEmbedModPSq p 0 0 1 ∈ H := by
    dsimp only at hg₂₁
    rw [← lift_transvection21_pow_p hp5 g₂₁ hg₂₁]
    exact pow_mem hg₂₁H p
  have hcomm_t21 :
      sl2Transvection21 (1 : ZMod (p ^ 2)) * lieEmbedModPSq p 0 1 0 *
        (sl2Transvection21 (1 : ZMod (p ^ 2)))⁻¹ * (lieEmbedModPSq p 0 1 0)⁻¹ =
        lieEmbedModPSq p (-1) 0 (-1) := by
    have hp2 : ((p : ZMod (p ^ 2)) ^ 2) = 0 := by
      simpa [sq] using zmod_ppow_zero_of_le p 2 2 (le_refl 2)
    rw [sl2Transvection21_inv, sl2_inv_eq (lieEmbedModPSq p 0 1 0)]
    ext i j
    fin_cases i <;> fin_cases j <;>
      simp [pLiftZMod_zero, pLiftZMod_one, pLiftZMod_neg] <;>
      first | done | (ring; done) | (linear_combination hp2; done) | (linear_combination -hp2; done)
  have hk₂₁ : (sl2Transvection21 (1 : ZMod (p ^ 2)))⁻¹ * g₂₁ ∈ sl2CongruenceKernel p := by
    change modPSqToModP p ((sl2Transvection21 (1 : ZMod (p ^ 2)))⁻¹ * g₂₁) = 1
    dsimp only at hg₂₁
    rw [map_mul, map_inv, hg₂₁]
    have hmap21 : modPSqToModP p (sl2Transvection21 (1 : ZMod (p ^ 2))) = sl2Transvection21 1 := by
      ext i j; rw [modPSqToModP_apply]; fin_cases i <;> fin_cases j <;> simp [-ZMod.castHom_apply]
    rw [hmap21, inv_mul_cancel]
  rcases (lieEmbedModPSq_surj_unique hp0 _ hk₂₁).exists with ⟨⟨a₀, b₀, c₀⟩, habc₀⟩
  have hg₂₁_eq : g₂₁ = sl2Transvection21 (1 : ZMod (p ^ 2)) * lieEmbedModPSq p a₀ b₀ c₀ := by
    rw [habc₀]; simp
  have hker_comm :
      lieEmbedModPSq p a₀ b₀ c₀ * lieEmbedModPSq p 0 1 0 =
        lieEmbedModPSq p 0 1 0 * lieEmbedModPSq p a₀ b₀ c₀ := by
    rw [← lieEmbedModPSq_add_hom, ← lieEmbedModPSq_add_hom]
    simp [add_comm]
  have hcomm_g21 :
      g₂₁ * lieEmbedModPSq p 0 1 0 * g₂₁⁻¹ * (lieEmbedModPSq p 0 1 0)⁻¹ =
        lieEmbedModPSq p (-1) 0 (-1) := by
    have hconj :
        g₂₁ * lieEmbedModPSq p 0 1 0 * g₂₁⁻¹ =
          sl2Transvection21 (1 : ZMod (p ^ 2)) * lieEmbedModPSq p 0 1 0 *
            (sl2Transvection21 (1 : ZMod (p ^ 2)))⁻¹ := by
      rw [hg₂₁_eq, mul_inv_rev, ← mul_assoc]
      have hmid :
          sl2Transvection21 (1 : ZMod (p ^ 2)) * lieEmbedModPSq p a₀ b₀ c₀ *
              lieEmbedModPSq p 0 1 0 * (lieEmbedModPSq p a₀ b₀ c₀)⁻¹ =
            sl2Transvection21 (1 : ZMod (p ^ 2)) * lieEmbedModPSq p 0 1 0 := by
        rw [mul_assoc (sl2Transvection21 (1 : ZMod (p ^ 2))), hker_comm, ← mul_assoc,
          mul_assoc _ (lieEmbedModPSq p a₀ b₀ c₀), mul_inv_cancel, mul_one]
      rw [hmid]
    rw [hconj, hcomm_t21]
  have he_diag_neg : lieEmbedModPSq p (-1) 0 0 ∈ H := by
    have hcH : lieEmbedModPSq p (-1) 0 (-1) ∈ H := by
      rw [← hcomm_g21]
      exact mul_mem (mul_mem (mul_mem hg₂₁H he₁₂H) (inv_mem hg₂₁H)) (inv_mem he₁₂H)
    have hprod := mul_mem hcH he₂₁H
    rw [← lieEmbedModPSq_add_hom] at hprod
    simpa using hprod
  have he₀₀H : lieEmbedModPSq p 1 0 0 ∈ H := by
    have hinv := inv_mem he_diag_neg
    have heq : (lieEmbedModPSq p (-1) 0 0)⁻¹ = lieEmbedModPSq p 1 0 0 := by
      apply inv_eq_of_mul_eq_one_right
      rw [← lieEmbedModPSq_add_hom]
      simp; ext i j; fin_cases i <;> fin_cases j <;> simp [pLiftZMod_zero]
    rwa [heq] at hinv
  have hnat_lie : ∀ (m : ℕ) (a b c : ZMod p),
      lieEmbedModPSq p a b c ∈ H →
        lieEmbedModPSq p ((m : ZMod p) * a) ((m : ZMod p) * b) ((m : ZMod p) * c) ∈ H := by
    intro m a b c hmem
    induction m with
    | zero =>
      simp
      have h1 : lieEmbedModPSq p 0 0 0 = 1 := by
        ext i j; fin_cases i <;> fin_cases j <;> simp [pLiftZMod_zero]
      rw [h1]; exact one_mem H
    | succ m ih =>
      push_cast
      simp only [add_mul, one_mul]
      rw [lieEmbedModPSq_add_hom]
      exact mul_mem ih hmem
  have hker_le : sl2CongruenceKernel p ≤ H := by
    intro k hk
    rcases (lieEmbedModPSq_surj_unique hp0 k hk).exists with ⟨⟨a, b, c⟩, rfl⟩
    have haH : lieEmbedModPSq p a 0 0 ∈ H := by
      have h := hnat_lie a.val 1 0 0 he₀₀H
      simpa [ZMod.natCast_zmod_val] using h
    have hbH : lieEmbedModPSq p 0 b 0 ∈ H := by
      have h := hnat_lie b.val 0 1 0 he₁₂H
      simpa [ZMod.natCast_zmod_val] using h
    have hcH : lieEmbedModPSq p 0 0 c ∈ H := by
      have h := hnat_lie c.val 0 0 1 he₂₁H
      simpa [ZMod.natCast_zmod_val] using h
    have hprod := mul_mem (mul_mem haH hbH) hcH
    rw [← lieEmbedModPSq_add_hom, ← lieEmbedModPSq_add_hom] at hprod
    simpa using hprod
  rw [Subgroup.eq_top_iff']
  intro x
  rcases hSurj (modPSqToModP p x) with ⟨⟨h, hhH⟩, hhx⟩
  have hker : h⁻¹ * x ∈ sl2CongruenceKernel p := by
    dsimp only at hhx
    change modPSqToModP p (h⁻¹ * x) = 1
    rw [map_mul, map_inv, hhx, inv_mul_cancel]
  have hx_eq : x = h * (h⁻¹ * x) := by group
  rw [hx_eq]
  exact mul_mem hhH (hker_le hker)

private theorem one_add_pow_of_sq_zero {A : Type*} [Ring A] (N : A) (hN2 : N * N = 0) (m : ℕ) :
    (1 + N) ^ m = 1 + (m : A) * N := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [pow_succ, ih]
    push_cast
    simp only [add_mul, mul_add, mul_one, one_mul, mul_assoc, hN2, mul_zero, zero_mul, add_zero]
    abel

private theorem modPPow_comp_transition (p n m : ℕ) (hn : 1 ≤ n) (hm : 1 ≤ m) (hnm : n ≤ m)
    (g : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ m))) :
    modPPowToModP p n hn (modPPowTransition p n m hnm g) = modPPowToModP p m hm g := by
  have hcomp :
      (ZMod.castHom (dvd_pow_self p (Nat.ne_of_gt (Nat.lt_of_lt_of_le Nat.zero_lt_one hn))) (ZMod p)).comp
        (ZMod.castHom (pow_dvd_pow p hnm) (ZMod (p ^ n))) =
      ZMod.castHom (dvd_pow_self p (Nat.ne_of_gt (Nat.lt_of_lt_of_le Nat.zero_lt_one hm))) (ZMod p) :=
    zmod_ringHom_eq _ _
  ext i j
  exact RingHom.congr_fun hcomp (g.1 i j)

private theorem sl2_mod_ppow_step_ge_two {p n : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p) (hn2 : 2 ≤ n)
    (H : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ (n + 1)))))
    (hPrev : ∀ y : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)),
      ∃ g ∈ H, modPPowTransition p n (n + 1) (Nat.le_succ n) g = y) :
    H = ⊤ := by
  have hp0 : 0 < p := by omega
  have hn1 : 1 ≤ n := by omega
  let R := ZMod (p ^ (n + 1))
  let pn : R := ((p ^ n : ℕ) : R)
  have hpn_sq : pn * pn = 0 := by
    dsimp only [pn]
    rw [← Nat.cast_mul, ← pow_add]
    exact zmod_ppow_zero_of_le p (n + 1) (n + n) (by omega)
  have hp_mul_pn : (p : R) * pn = 0 := by
    dsimp only [pn]
    rw [← Nat.cast_mul, mul_comm p (p ^ n), ← pow_succ]
    exact ZMod.natCast_self (p ^ (n + 1))
  let pnm1 : R := ((p ^ (n - 1) : ℕ) : R)
  have hp_mul_pnm1 : (p : R) * pnm1 = pn := by
    dsimp only [pnm1, pn]
    rw [← Nat.cast_mul, mul_comm p (p ^ (n - 1)), ← pow_succ, Nat.sub_add_cancel hn1]
  have hpnm1_mul_pn : pnm1 * pn = 0 := by
    dsimp only [pnm1, pn]
    rw [← Nat.cast_mul, ← pow_add]
    exact zmod_ppow_zero_of_le p (n + 1) (n - 1 + n) (by omega)
  let lieStep : R → R → R → Matrix.SpecialLinearGroup (Fin 2) R := fun a b c =>
    sl2Mk !![1 + pn * a, pn * b; pn * c, 1 - pn * a] (by
      simp only [Matrix.det_fin_two_of]
      calc
        (1 + pn * a) * (1 - pn * a) - (pn * b) * (pn * c)
          = 1 - (pn * pn) * (a * a + b * c) := by ring
        _ = 1 := by rw [hpn_sq]; ring)
  have hlie_mul : ∀ a₁ b₁ c₁ a₂ b₂ c₂ : R,
      lieStep a₁ b₁ c₁ * lieStep a₂ b₂ c₂ = lieStep (a₁ + a₂) (b₁ + b₂) (c₁ + c₂) := by
    intro a₁ b₁ c₁ a₂ b₂ c₂
    ext i j
    fin_cases i <;> fin_cases j <;> simp [lieStep]
    · calc
        (1 + pn * a₁) * (1 + pn * a₂) + pn * b₁ * (pn * c₂)
          = 1 + pn * (a₁ + a₂) + (pn * pn) * (a₁ * a₂ + b₁ * c₂) := by ring
        _ = 1 + pn * (a₁ + a₂) := by rw [hpn_sq]; ring
    · calc
        (1 + pn * a₁) * (pn * b₂) + pn * b₁ * (1 - pn * a₂)
          = pn * (b₁ + b₂) + (pn * pn) * (a₁ * b₂ - b₁ * a₂) := by ring
        _ = pn * (b₁ + b₂) := by rw [hpn_sq]; ring
    · calc
        pn * c₁ * (1 + pn * a₂) + (1 - pn * a₁) * (pn * c₂)
          = pn * (c₁ + c₂) + (pn * pn) * (c₁ * a₂ - a₁ * c₂) := by ring
        _ = pn * (c₁ + c₂) := by rw [hpn_sq]; ring
    · calc
        pn * c₁ * (pn * b₂) + (1 - pn * a₁) * (1 - pn * a₂)
          = 1 - pn * (a₁ + a₂) + (pn * pn) * (c₁ * b₂ + a₁ * a₂) := by ring
        _ = 1 - pn * (a₁ + a₂) := by rw [hpn_sq]; ring
  have hker_decomp : ∀ k : Matrix.SpecialLinearGroup (Fin 2) R,
      modPPowTransition p n (n + 1) (Nat.le_succ n) k = 1 →
      ∃ qa qb qc : ℕ, k = lieStep (qa : R) (qb : R) (qc : R) := by
    intro k hk
    let φ := ZMod.castHom (pow_dvd_pow p (Nat.le_succ n)) (ZMod (p ^ n))
    have hk00 : φ (k.1 0 0 - 1) = 0 := by
      rw [map_sub, map_one]
      have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)) => M.1 0 0) hk
      rw [modPPowTransition_apply, sl2_one_apply] at h
      simp only [Matrix.one_apply_eq] at h
      exact sub_eq_zero.mpr h
    have hk01 : φ (k.1 0 1) = 0 := by
      have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)) => M.1 0 1) hk
      rw [modPPowTransition_apply, sl2_one_apply] at h
      simpa only [Matrix.one_apply_ne (by decide : (0 : Fin 2) ≠ 1)] using h
    have hk10 : φ (k.1 1 0) = 0 := by
      have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)) => M.1 1 0) hk
      rw [modPPowTransition_apply, sl2_one_apply] at h
      simpa only [Matrix.one_apply_ne (by decide : (1 : Fin 2) ≠ 0)] using h
    have hk11 : φ (k.1 1 1 - 1) = 0 := by
      rw [map_sub, map_one]
      have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)) => M.1 1 1) hk
      rw [modPPowTransition_apply, sl2_one_apply] at h
      simp only [Matrix.one_apply_eq] at h
      exact sub_eq_zero.mpr h
    rcases zmod_ker_step_decomp hp0 hn1 (k.1 0 0 - 1) hk00 with ⟨qa, _, hka⟩
    rcases zmod_ker_step_decomp hp0 hn1 (k.1 0 1) hk01 with ⟨qb, _, hkb⟩
    rcases zmod_ker_step_decomp hp0 hn1 (k.1 1 0) hk10 with ⟨qc, _, hkc⟩
    rcases zmod_ker_step_decomp hp0 hn1 (k.1 1 1 - 1) hk11 with ⟨qd, _, hkd⟩
    have hk00_eq : k.1 0 0 = 1 + pn * (qa : R) := by dsimp only [pn]; linear_combination hka
    have hk01_eq : k.1 0 1 = pn * (qb : R) := hkb
    have hk10_eq : k.1 1 0 = pn * (qc : R) := hkc
    have hk11_eq : k.1 1 1 = 1 + pn * (qd : R) := by dsimp only [pn]; linear_combination hkd
    have hdet_k : k.1 0 0 * k.1 1 1 - k.1 0 1 * k.1 1 0 = 1 := by
      exact sl2_det_two k
    rw [hk00_eq, hk11_eq, hk01_eq, hk10_eq] at hdet_k
    have had0 : pn * (qa : R) + pn * (qd : R) = 0 := by
      have hexp :
          (1 + pn * (qa : R)) * (1 + pn * (qd : R)) - (pn * (qb : R)) * (pn * (qc : R)) =
            1 + (pn * (qa : R) + pn * (qd : R)) + (pn * pn) * ((qa : R) * (qd : R) - (qb : R) * (qc : R)) := by
        ring
      rw [hexp, hpn_sq, zero_mul, add_zero] at hdet_k
      linear_combination hdet_k
    have hk11_neg : k.1 1 1 = 1 - pn * (qa : R) := by
      rw [hk11_eq]; linear_combination had0
    refine ⟨qa, qb, qc, ?_⟩
    ext i j
    fin_cases i <;> fin_cases j <;> simp [lieStep, hk00_eq, hk01_eq, hk10_eq, hk11_neg]
  -- Lift `1 + p^{n-1} E₁₂` and raise to `p`-th power -> `lieStep 0 1 0 ∈ H`
  rcases hPrev (sl2Transvection12 ((p ^ (n - 1) : ℕ) : ZMod (p ^ n))) with ⟨g₁₂, hg₁₂H, hg₁₂_red⟩
  have he₁₂H : lieStep 0 1 0 ∈ H := by
    have hk : (sl2Transvection12 pnm1)⁻¹ * g₁₂ ∈ (modPPowTransition p n (n + 1) (Nat.le_succ n)).ker := by
      change modPPowTransition p n (n + 1) (Nat.le_succ n) ((sl2Transvection12 pnm1)⁻¹ * g₁₂) = 1
      rw [map_mul, map_inv, hg₁₂_red]
      have hmap : modPPowTransition p n (n + 1) (Nat.le_succ n) (sl2Transvection12 pnm1) =
          sl2Transvection12 ((p ^ (n - 1) : ℕ) : ZMod (p ^ n)) := by
        ext i j; rw [modPPowTransition_apply]; fin_cases i <;> fin_cases j <;>
          simp [pnm1, -ZMod.castHom_apply]
      rw [hmap, inv_mul_cancel]
    rcases hker_decomp _ hk with ⟨qa, qb, qc, hkeq⟩
    have hg_eq : g₁₂ = sl2Transvection12 pnm1 * lieStep (qa : R) (qb : R) (qc : R) := by
      rw [← hkeq]; group
    let N : Matrix (Fin 2) (Fin 2) R :=
      !![pn * (qa : R), pnm1 + pn * (qb : R); pn * (qc : R), -(pn * (qa : R))]
    have hg_mat : g₁₂.1 = 1 + N := by
      rw [hg_eq]
      ext i j; fin_cases i <;> fin_cases j <;> simp [lieStep, N] <;>
        first | done | (ring; done) | (linear_combination (qc : R) * hpnm1_mul_pn; done) |
          (linear_combination -(qc : R) * hpnm1_mul_pn; done) |
          (linear_combination (qa : R) * hpnm1_mul_pn; done) |
          (linear_combination -(qa : R) * hpnm1_mul_pn; done)
    have hN2 : N * N = 0 := by
      ext i j
      fin_cases i <;> fin_cases j <;> simp [N] <;>
        first | done | (ring; done) |
          (linear_combination ((qa : R) * (qa : R) + (qb : R) * (qc : R)) * hpn_sq +
            (qc : R) * hpnm1_mul_pn; done)
    have hpow_mat : (g₁₂ ^ p).1 = 1 + (p : R) • N := by
      rw [Matrix.SpecialLinearGroup.coe_pow, hg_mat, one_add_pow_of_sq_zero N hN2 p,
        mat2_natCast_mul]
    have hgp_eq : g₁₂ ^ p = lieStep 0 1 0 := by
      ext i j
      have hentry := congrFun (congrFun hpow_mat i) j
      rw [hentry]
      fin_cases i <;> fin_cases j <;> simp [N, lieStep] <;>
        first | done | (ring; done) | (linear_combination (qa : R) * hp_mul_pn; done) |
          (linear_combination -(qa : R) * hp_mul_pn; done) |
          (linear_combination (qc : R) * hp_mul_pn; done) |
          (linear_combination hp_mul_pnm1 + (qb : R) * hp_mul_pn; done)
    rw [← hgp_eq]
    exact pow_mem hg₁₂H p
  -- Lift `1 + p^{n-1} E₂₁` and raise to `p`-th power -> `lieStep 0 0 1 ∈ H`
  rcases hPrev (sl2Transvection21 ((p ^ (n - 1) : ℕ) : ZMod (p ^ n))) with ⟨g₂₁, hg₂₁H, hg₂₁_red⟩
  have he₂₁H : lieStep 0 0 1 ∈ H := by
    have hk : (sl2Transvection21 pnm1)⁻¹ * g₂₁ ∈ (modPPowTransition p n (n + 1) (Nat.le_succ n)).ker := by
      change modPPowTransition p n (n + 1) (Nat.le_succ n) ((sl2Transvection21 pnm1)⁻¹ * g₂₁) = 1
      rw [map_mul, map_inv, hg₂₁_red]
      have hmap : modPPowTransition p n (n + 1) (Nat.le_succ n) (sl2Transvection21 pnm1) =
          sl2Transvection21 ((p ^ (n - 1) : ℕ) : ZMod (p ^ n)) := by
        ext i j; rw [modPPowTransition_apply]; fin_cases i <;> fin_cases j <;>
          simp [pnm1, -ZMod.castHom_apply]
      rw [hmap, inv_mul_cancel]
    rcases hker_decomp _ hk with ⟨qa, qb, qc, hkeq⟩
    have hg_eq : g₂₁ = sl2Transvection21 pnm1 * lieStep (qa : R) (qb : R) (qc : R) := by
      rw [← hkeq]; group
    let N : Matrix (Fin 2) (Fin 2) R :=
      !![pn * (qa : R), pn * (qb : R); pnm1 + pn * (qc : R), -(pn * (qa : R))]
    have hg_mat : g₂₁.1 = 1 + N := by
      rw [hg_eq]
      ext i j; fin_cases i <;> fin_cases j <;> simp [lieStep, N] <;>
        first | done | (ring; done) | (linear_combination (qa : R) * hpnm1_mul_pn; done) |
          (linear_combination -(qa : R) * hpnm1_mul_pn; done) |
          (linear_combination (qb : R) * hpnm1_mul_pn; done) |
          (linear_combination -(qb : R) * hpnm1_mul_pn; done)
    have hN2 : N * N = 0 := by
      ext i j
      fin_cases i <;> fin_cases j <;> simp [N] <;>
        first | done | (ring; done) |
          (linear_combination ((qa : R) * (qa : R) + (qb : R) * (qc : R)) * hpn_sq +
            (qb : R) * hpnm1_mul_pn; done)
    have hpow_mat : (g₂₁ ^ p).1 = 1 + (p : R) • N := by
      rw [Matrix.SpecialLinearGroup.coe_pow, hg_mat, one_add_pow_of_sq_zero N hN2 p,
        mat2_natCast_mul]
    have hgp_eq : g₂₁ ^ p = lieStep 0 0 1 := by
      ext i j
      have hentry := congrFun (congrFun hpow_mat i) j
      rw [hentry]
      fin_cases i <;> fin_cases j <;> simp [N, lieStep] <;>
        first | done | (ring; done) | (linear_combination (qa : R) * hp_mul_pn; done) |
          (linear_combination -(qa : R) * hp_mul_pn; done) |
          (linear_combination (qb : R) * hp_mul_pn; done) |
          (linear_combination hp_mul_pnm1 + (qc : R) * hp_mul_pn; done)
    rw [← hgp_eq]
    exact pow_mem hg₂₁H p
  -- Commutator with lift of `T₂₁(1)` -> `lieStep 1 0 0 ∈ H`
  rcases hPrev (sl2Transvection21 1) with ⟨h₂₁, hh₂₁H, hh₂₁_red⟩
  have he₀₀H : lieStep 1 0 0 ∈ H := by
    have hk : (sl2Transvection21 (1 : R))⁻¹ * h₂₁ ∈ (modPPowTransition p n (n + 1) (Nat.le_succ n)).ker := by
      change modPPowTransition p n (n + 1) (Nat.le_succ n) ((sl2Transvection21 (1 : R))⁻¹ * h₂₁) = 1
      rw [map_mul, map_inv, hh₂₁_red]
      have hmap : modPPowTransition p n (n + 1) (Nat.le_succ n) (sl2Transvection21 (1 : R)) =
          sl2Transvection21 1 := by
        ext i j; rw [modPPowTransition_apply]; fin_cases i <;> fin_cases j <;>
          simp [-ZMod.castHom_apply]
      rw [hmap, inv_mul_cancel]
    rcases hker_decomp _ hk with ⟨qa, qb, qc, hkeq⟩
    have hh_eq : h₂₁ = sl2Transvection21 (1 : R) * lieStep (qa : R) (qb : R) (qc : R) := by
      rw [← hkeq]; group
    have hcomm_ker :
        lieStep (qa : R) (qb : R) (qc : R) * lieStep 0 1 0 =
          lieStep 0 1 0 * lieStep (qa : R) (qb : R) (qc : R) := by
      rw [hlie_mul, hlie_mul]; simp [add_comm]
    have hcomm_eq :
        h₂₁ * lieStep 0 1 0 * h₂₁⁻¹ * (lieStep 0 1 0)⁻¹ = lieStep (-1) 0 (-1) := by
      have hconj :
          h₂₁ * lieStep 0 1 0 * h₂₁⁻¹ =
            sl2Transvection21 (1 : R) * lieStep 0 1 0 * (sl2Transvection21 (1 : R))⁻¹ := by
        rw [hh_eq, mul_inv_rev, ← mul_assoc]
        have hmid :
            sl2Transvection21 (1 : R) * lieStep (qa : R) (qb : R) (qc : R) *
                lieStep 0 1 0 * (lieStep (qa : R) (qb : R) (qc : R))⁻¹ =
              sl2Transvection21 (1 : R) * lieStep 0 1 0 := by
          rw [mul_assoc (sl2Transvection21 (1 : R)), hcomm_ker, ← mul_assoc,
            mul_assoc _ (lieStep (qa : R) (qb : R) (qc : R)), mul_inv_cancel, mul_one]
        rw [hmid]
      rw [hconj, sl2Transvection21_inv, sl2_inv_eq (lieStep 0 1 0)]
      ext i j; fin_cases i <;> fin_cases j <;> simp [lieStep] <;>
        first | done | (ring; done) | (linear_combination hpn_sq; done) | (linear_combination -hpn_sq; done)
    have hcH : lieStep (-1) 0 (-1) ∈ H := by
      rw [← hcomm_eq]
      exact mul_mem (mul_mem (mul_mem hh₂₁H he₁₂H) (inv_mem hh₂₁H)) (inv_mem he₁₂H)
    have hneg1 : lieStep (-1) 0 0 ∈ H := by
      have hprod := mul_mem hcH he₂₁H
      rw [hlie_mul] at hprod
      simpa using hprod
    have hinv := inv_mem hneg1
    have heq : (lieStep (-1) 0 0)⁻¹ = lieStep 1 0 0 := by
      apply inv_eq_of_mul_eq_one_right
      rw [hlie_mul]; simp
      ext i j; fin_cases i <;> fin_cases j <;> simp [lieStep]
    rwa [heq] at hinv
  have hlie_nat : ∀ (m : ℕ) (a b c : R),
      lieStep a b c ∈ H → lieStep ((m : R) * a) ((m : R) * b) ((m : R) * c) ∈ H := by
    intro m a b c hmem
    induction m with
    | zero =>
      simp
      have h0 : lieStep 0 0 0 = 1 := by
        ext i j; fin_cases i <;> fin_cases j <;> simp [lieStep]
      rw [h0]; exact one_mem H
    | succ m ih =>
      push_cast
      have hmul := mul_mem ih hmem
      rw [hlie_mul] at hmul
      simpa [add_mul, one_mul] using hmul
  rw [Subgroup.eq_top_iff']
  intro x
  rcases hPrev (modPPowTransition p n (n + 1) (Nat.le_succ n) x) with ⟨h, hhH, hhx⟩
  have hker : modPPowTransition p n (n + 1) (Nat.le_succ n) (h⁻¹ * x) = 1 := by
    rw [map_mul, map_inv, hhx, inv_mul_cancel]
  rcases hker_decomp (h⁻¹ * x) hker with ⟨qa, qb, qc, hkeq⟩
  have haH : lieStep (qa : R) 0 0 ∈ H := by simpa using hlie_nat qa 1 0 0 he₀₀H
  have hbH : lieStep 0 (qb : R) 0 ∈ H := by simpa using hlie_nat qb 0 1 0 he₁₂H
  have hcH : lieStep 0 0 (qc : R) ∈ H := by simpa using hlie_nat qc 0 0 1 he₂₁H
  have hkerH : h⁻¹ * x ∈ H := by
    rw [hkeq]
    have hprod := mul_mem (mul_mem haH hbH) hcH
    rw [hlie_mul, hlie_mul] at hprod
    simpa using hprod
  have hx_eq : x = h * (h⁻¹ * x) := by group
  rw [hx_eq]
  exact mul_mem hhH hkerH

private theorem sl2_mod_ppow_frattini {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p) :
    ∀ (n : ℕ) (hn : 1 ≤ n)
      (H : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)))),
      Function.Surjective (fun h : H => modPPowToModP p n hn h.1) → H = ⊤ := by
  have hp0 : 0 < p := by omega
  haveI : NeZero p := ⟨Nat.ne_of_gt hp0⟩
  intro n hn
  induction n, hn using Nat.le_induction with
  | base =>
    intro H hSurj
    have hinj : Function.Injective (modPPowToModP p 1 (le_refl 1)) := by
      intro x y hxy
      ext i j
      have hentry : (ZMod.castHom (dvd_pow_self p (Nat.ne_of_gt (Nat.lt_of_lt_of_le Nat.zero_lt_one (le_refl 1)))) (ZMod p)) (x.1 i j) =
          (ZMod.castHom (dvd_pow_self p (Nat.ne_of_gt (Nat.lt_of_lt_of_le Nat.zero_lt_one (le_refl 1)))) (ZMod p)) (y.1 i j) := by
        have h0 := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod p) => M.1 i j) hxy
        rwa [modPPowToModP_apply, modPPowToModP_apply] at h0
      haveI : NeZero (p ^ 1) := ⟨Nat.ne_of_gt (pow_pos hp0 1)⟩
      have hlt_x : (x.1 i j).val < p := by simpa [pow_one] using ZMod.val_lt (x.1 i j)
      have hlt_y : (y.1 i j).val < p := by simpa [pow_one] using ZMod.val_lt (y.1 i j)
      have hx_cast : ((x.1 i j).val : ZMod (p ^ 1)) = x.1 i j := ZMod.natCast_zmod_val _
      have hy_cast : ((y.1 i j).val : ZMod (p ^ 1)) = y.1 i j := ZMod.natCast_zmod_val _
      rw [← hx_cast, ← hy_cast, map_natCast, map_natCast] at hentry
      have hv := congrArg ZMod.val hentry
      rw [ZMod.val_natCast, ZMod.val_natCast, Nat.mod_eq_of_lt hlt_x, Nat.mod_eq_of_lt hlt_y] at hv
      rw [← hx_cast, ← hy_cast, hv]
    rw [Subgroup.eq_top_iff']
    intro x
    rcases hSurj (modPPowToModP p 1 (le_refl 1) x) with ⟨⟨h, hhH⟩, hhx⟩
    have : h = x := hinj hhx
    rwa [← this]
  | succ n hn ih =>
    intro H hSurj
    by_cases hn1 : n = 1
    · subst hn1
      exact sl2_mod_psq_frattini hp5 H hSurj
    · have hn2 : 2 ≤ n := by omega
      let H_n := H.map (modPPowTransition p n (n + 1) (Nat.le_succ n))
      have hSurj_n : Function.Surjective (fun h : H_n => modPPowToModP p n hn h.1) := by
        intro s
        rcases hSurj s with ⟨⟨g, hgH⟩, hgs⟩
        refine ⟨⟨modPPowTransition p n (n + 1) (Nat.le_succ n) g, Subgroup.mem_map_of_mem _ hgH⟩, ?_⟩
        dsimp only
        rw [modPPow_comp_transition p n (n + 1) hn (by omega) (Nat.le_succ n) g]
        exact hgs
      have hHn_top : H_n = ⊤ := ih H_n hSurj_n
      refine sl2_mod_ppow_step_ge_two hp5 hn2 H ?_
      intro y
      have hy : y ∈ H_n := by rw [hHn_top]; trivial
      rcases Subgroup.mem_map.mp hy with ⟨g, hgH, hgy⟩
      exact ⟨g, hgH, hgy⟩

private theorem gl2ModPPowMatrix_mul (p n : ℕ) (hn : 1 ≤ n)
    (A B : Matrix.GeneralLinearGroup (Fin 2) (ZMod (p ^ n))) :
    gl2ModPPowMatrix p n hn (A * B) =
      gl2ModPPowMatrix p n hn A * gl2ModPPowMatrix p n hn B := by
  unfold gl2ModPPowMatrix
  change (A.1 * B.1).map _ = (A.1.map _) * (B.1.map _)
  ext i j
  simp [Matrix.mul_apply, -ZMod.castHom_apply]

private theorem gl2ModPPowMatrix_one (p n : ℕ) (hn : 1 ≤ n) :
    gl2ModPPowMatrix p n hn 1 = 1 := by
  ext i j; fin_cases i <;> fin_cases j <;> simp [gl2ModPPowMatrix, -ZMod.castHom_apply]

private theorem gl2ModPPowMatrix_inv_of_sl2 (p n : ℕ) (hn : 1 ≤ n)
    (g : Matrix.GeneralLinearGroup (Fin 2) (ZMod (p ^ n)))
    (s : Matrix.SpecialLinearGroup (Fin 2) (ZMod p))
    (hgs : gl2ModPPowMatrix p n hn g = s.1) :
    gl2ModPPowMatrix p n hn (g⁻¹) = (s⁻¹).1 := by
  have h1 : gl2ModPPowMatrix p n hn g * gl2ModPPowMatrix p n hn (g⁻¹) = 1 := by
    rw [← gl2ModPPowMatrix_mul, mul_inv_cancel, gl2ModPPowMatrix_one]
  rw [hgs] at h1
  have h2 : (s⁻¹).1 * (s.1 * gl2ModPPowMatrix p n hn (g⁻¹)) = (s⁻¹).1 * 1 :=
    congrArg ((s⁻¹).1 * ·) h1
  have h3 : (s⁻¹).1 * s.1 = 1 := by
    rw [← Matrix.SpecialLinearGroup.coe_mul, inv_mul_cancel, Matrix.SpecialLinearGroup.coe_one]
  rw [← Matrix.mul_assoc, h3, Matrix.one_mul, Matrix.mul_one] at h2
  exact h2

private theorem gl2_commutator_in_sl2 {R : Type*} [CommRing R]
    (x y : Matrix.GeneralLinearGroup (Fin 2) R) :
    ∃ s : Matrix.SpecialLinearGroup (Fin 2) R, sl2ToGL2 s = x * y * x⁻¹ * y⁻¹ := by
  have hdet_unit : Matrix.GeneralLinearGroup.det (x * y * x⁻¹ * y⁻¹) = 1 := by
    rw [map_mul, map_mul, map_mul, map_inv, map_inv]
    have hcomm :
        Matrix.GeneralLinearGroup.det x * Matrix.GeneralLinearGroup.det y =
          Matrix.GeneralLinearGroup.det y * Matrix.GeneralLinearGroup.det x := mul_comm _ _
    rw [hcomm]
    group
  have hdet_one : (x * y * x⁻¹ * y⁻¹).1.det = 1 :=
    congrArg Units.val hdet_unit
  refine ⟨⟨(x * y * x⁻¹ * y⁻¹).1, hdet_one⟩, ?_⟩
  ext i j; rfl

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
  refine ⟨?_, ?_⟩
  · intro p _ hp5
    have hp0 : 0 < p := by omega
    haveI : NeZero p := ⟨Nat.ne_of_gt hp0⟩
    refine ⟨isUnit_iff_ne_zero.mpr (zmod_two_ne_zero hp5),
      isUnit_iff_ne_zero.mpr (by
        simpa [show (2 ^ 2 - 1 : ZMod p) = 3 by norm_num] using zmod_three_ne_zero hp5),
      lieEmbedModPSq_add_hom,
      lieEmbedModPSq_mem_ker,
      lieEmbedModPSq_surj_unique hp0,
      ?_, ?_,
      lift_transvection12_pow_p hp5,
      lift_transvection21_pow_p hp5,
      sl2_mod_ppow_frattini hp5,
      ?_, ?_⟩
    · intro u
      rw [sl2Diag_inv, sl2_inv_eq (lieEmbedModPSq p 0 1 0)]
      have hcast_u := pLiftZMod_mul_cast (p := p) (((u : ZMod (p ^ 2)) ^ 2 - 1)) 1
      simp only [map_sub, map_pow, map_one, mul_one] at hcast_u
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [pLiftZMod_zero, -ZMod.castHom_apply]
      rw [← hcast_u]
      ring
    · have hp2 : ((p : ZMod (p ^ 2)) ^ 2) = 0 := by
        simpa [sq] using zmod_ppow_zero_of_le p 2 2 (le_refl 2)
      rw [sl2Transvection21_inv, sl2_inv_eq (lieEmbedModPSq p 0 1 0)]
      ext i j
      fin_cases i <;> fin_cases j <;>
        simp [pLiftZMod_zero, pLiftZMod_one, pLiftZMod_neg] <;>
        first | done | (ring; done) | (linear_combination hp2; done) | (linear_combination -hp2; done)
    · intro H hCompat hH1
      have hsurj1 : Function.Surjective (modPPowToModP p 1 (le_refl 1)) := by
        have hIm_top : (⊤ : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 1)))).map
            (modPPowToModP p 1 (le_refl 1)) = ⊤ := by
          apply top_unique
          rw [← sl2_field_elem_eq_top (ZMod p), sl2ElemSubgroup, Subgroup.closure_le]
          intro s hs
          rcases hs with ⟨a, rfl⟩ | ⟨b, rfl⟩
          · refine ⟨sl2Transvection12 (a.val : ZMod (p ^ 1)), trivial, ?_⟩
            ext i j; rw [modPPowToModP_apply]; fin_cases i <;> fin_cases j <;>
              simp [-ZMod.castHom_apply, ZMod.natCast_zmod_val]
          · refine ⟨sl2Transvection21 (b.val : ZMod (p ^ 1)), trivial, ?_⟩
            ext i j; rw [modPPowToModP_apply]; fin_cases i <;> fin_cases j <;>
              simp [-ZMod.castHom_apply, ZMod.natCast_zmod_val]
        intro s
        have hs : s ∈ (⊤ : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ 1)))).map
            (modPPowToModP p 1 (le_refl 1)) := by rw [hIm_top]; trivial
        rcases Subgroup.mem_map.mp hs with ⟨y, _, hys⟩
        exact ⟨y, hys⟩
      have hAllTop : ∀ (n : ℕ) (hn : 1 ≤ n), H n hn = ⊤ := by
        intro n hn
        apply sl2_mod_ppow_frattini hp5 n hn (H n hn)
        intro s
        rcases hsurj1 s with ⟨y, hys⟩
        have hyH1 : y ∈ (H n hn).map (modPPowTransition p 1 n hn) := by
          rw [← hCompat 1 n (le_refl 1) hn hn, hH1]; trivial
        rcases Subgroup.mem_map.mp hyH1 with ⟨g, hgH, hgy⟩
        refine ⟨⟨g, hgH⟩, ?_⟩
        dsimp only
        rw [← modPPow_comp_transition p 1 n (le_refl 1) hn hn g, hgy, hys]
      refine ⟨hAllTop, ?_⟩
      intro x _ n hn
      rw [hAllTop n hn]
      trivial
    · intro n hn Htilde hModP
      let H := Htilde.comap (sl2ToGL2 (R := ZMod (p ^ n)))
      have hH_surj : Function.Surjective (fun h : H => modPPowToModP p n hn h.1) := by
        let Im := H.map (modPPowToModP p n hn)
        have hIm_top : Im = ⊤ := by
          apply top_unique
          rw [← sl2_field_elem_eq_top (ZMod p), sl2ElemSubgroup, Subgroup.closure_le]
          intro s hs
          rcases sl2_modp_every_transvection_is_commutator hp5 with ⟨h12, h21⟩
          have hlift_comm : ∀ x y : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
              x * y * x⁻¹ * y⁻¹ ∈ Im := by
            intro x y
            rcases hModP x with ⟨gx, hgxH, hgx⟩
            rcases hModP y with ⟨gy, hgyH, hgy⟩
            have hcH : gx * gy * gx⁻¹ * gy⁻¹ ∈ Htilde :=
              mul_mem (mul_mem (mul_mem hgxH hgyH) (inv_mem hgxH)) (inv_mem hgyH)
            rcases gl2_commutator_in_sl2 gx gy with ⟨sc, hsc_eq⟩
            have hscH : sc ∈ H := by
              change sl2ToGL2 sc ∈ Htilde
              rwa [hsc_eq]
            refine ⟨sc, hscH, ?_⟩
            ext i j
            have hmat : (modPPowToModP p n hn sc).1 = gl2ModPPowMatrix p n hn (sl2ToGL2 sc) := rfl
            have hinv_x := gl2ModPPowMatrix_inv_of_sl2 p n hn gx x hgx
            have hinv_y := gl2ModPPowMatrix_inv_of_sl2 p n hn gy y hgy
            have hmul_c : gl2ModPPowMatrix p n hn (gx * gy * gx⁻¹ * gy⁻¹) =
                x.1 * y.1 * (x⁻¹).1 * (y⁻¹).1 := by
              rw [gl2ModPPowMatrix_mul, gl2ModPPowMatrix_mul, gl2ModPPowMatrix_mul,
                hgx, hgy, hinv_x, hinv_y]
            rw [hsc_eq] at hmat
            rw [hmat, hmul_c]
            rfl
          rcases hs with ⟨a, rfl⟩ | ⟨b, rfl⟩
          · rcases h12 a with ⟨x, y, hxy⟩
            rw [← hxy]; exact hlift_comm x y
          · rcases h21 b with ⟨x, y, hxy⟩
            rw [← hxy]; exact hlift_comm x y
        intro s
        have hs : s ∈ Im := by rw [hIm_top]; trivial
        rcases Subgroup.mem_map.mp hs with ⟨g, hgH, hgs⟩
        exact ⟨⟨g, hgH⟩, hgs⟩
      have hH_top : H = ⊤ := sl2_mod_ppow_frattini hp5 n hn H hH_surj
      have hSL_in : ∀ s : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)), sl2ToGL2 s ∈ Htilde := by
        intro s
        have : s ∈ H := by rw [hH_top]; trivial
        exact this
      have hDet_iff : ∀ A : Matrix.GeneralLinearGroup (Fin 2) (ZMod (p ^ n)),
          A ∈ Htilde ↔ ∃ B ∈ Htilde, A.1.det = B.1.det := by
        intro A
        refine ⟨fun hA => ⟨A, hA, rfl⟩, ?_⟩
        rintro ⟨B, hBH, hdet⟩
        let C := B⁻¹ * A
        have hC_det : C.1.det = 1 := by
          have hBB : (B⁻¹ * B).1.det = 1 := by simp
          change ((B⁻¹).1 * A.1).det = 1
          rw [Matrix.det_mul, hdet, ← Matrix.det_mul]
          exact hBB
        let sC : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)) := ⟨C.1, hC_det⟩
        have hsC_eq : sl2ToGL2 sC = C := by ext i j; rfl
        have hCH : C ∈ Htilde := by rw [← hsC_eq]; exact hSL_in sC
        have hA_eq : A = B * C := by dsimp only [C]; group
        rw [hA_eq]
        exact mul_mem hBH hCH
      refine ⟨hSL_in, hDet_iff, ?_⟩
      intro hDetSurj
      rw [Subgroup.eq_top_iff']
      intro A
      rcases hDetSurj (Matrix.GeneralLinearGroup.det A) with ⟨⟨B, hBH⟩, hBA⟩
      rw [hDet_iff]
      refine ⟨B, hBH, ?_⟩
      have hv := congrArg Units.val hBA
      exact hv.symm
  · haveI : NeZero 5 := ⟨by decide⟩
    refine ⟨by decide, lieEmbedModPSq_mem_ker 0 1 0, ?_⟩
    intro h1
    have hv := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (5 ^ 2)) => M.1 0 1) h1
    change pLiftZMod 5 1 = 0 at hv
    unfold pLiftZMod at hv
    revert hv
    decide

-- Goursat Projective-Graph Dichotomy & `m`-Factor Ribet–Goursat Product Lift (Theorem 4)

private theorem sl2_neg_one_mul {R : Type*} [CommRing R]
    (g : Matrix.SpecialLinearGroup (Fin 2) R) : (-1) * g = -g := by
  ext i j; simp

private theorem sl2_mul_neg_one {R : Type*} [CommRing R]
    (g : Matrix.SpecialLinearGroup (Fin 2) R) : g * (-1) = -g := by
  ext i j; simp

private theorem sl2_neg_neg {R : Type*} [CommRing R]
    (g : Matrix.SpecialLinearGroup (Fin 2) R) : -(-g) = g := by
  ext i j; simp

private theorem goursat_sl2_pair_dichotomy {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p)
    (G : Subgroup
      (Matrix.SpecialLinearGroup (Fin 2) (ZMod p) ×
        Matrix.SpecialLinearGroup (Fin 2) (ZMod p)))
    (hπ₁ : Function.Surjective (fun x : G => x.1.1))
    (hπ₂ : Function.Surjective (fun x : G => x.1.2))
    (hNotGraph : ¬ IsProjectiveSL2Graph G) :
    (∃ g₀ : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
      g₀ ≠ 1 ∧ g₀ ≠ -1 ∧ ((1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod p)), g₀) ∈ G) ∧
    G = ⊤ := by
  let N₂ : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) :=
    { carrier := {y | ((1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod p)), y) ∈ G}
      mul_mem' := fun {a b} ha hb => by
        change (1, a * b) ∈ G
        have : ((1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod p)), a * b) = (1, a) * (1, b) := by
          ext <;> simp
        rw [this]; exact mul_mem ha hb
      one_mem' := one_mem G
      inv_mem' := fun {a} ha => by
        change (1, a⁻¹) ∈ G
        have : ((1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod p)), a⁻¹) = (1, a)⁻¹ := by
          ext <;> simp
        rw [this]; exact inv_mem ha }
  haveI hN₂_norm : N₂.Normal := by
    constructor
    intro n hn s
    rcases hπ₂ s with ⟨⟨⟨x, y⟩, hxyG⟩, hys⟩
    dsimp only at hys
    rw [hys] at hxyG
    change (1, s * n * s⁻¹) ∈ G
    have hconj : ((1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod p)), s * n * s⁻¹) =
        (x, s) * (1, n) * (x, s)⁻¹ := by
      ext <;> simp
    rw [hconj]
    exact mul_mem (mul_mem hxyG hn) (inv_mem hxyG)
  have hWit : ∃ g₀ ∈ N₂, g₀ ≠ 1 ∧ g₀ ≠ -1 := by
    by_contra hNo
    push_neg at hNo
    have hCenter : ∀ y ∈ N₂, y = 1 ∨ y = -1 := by
      intro y hy
      by_cases hy1 : y = 1
      · exact Or.inl hy1
      · exact Or.inr (hNo y hy hy1)
    let φ : Matrix.SpecialLinearGroup (Fin 2) (ZMod p) →
        Matrix.SpecialLinearGroup (Fin 2) (ZMod p) :=
      fun x => (Classical.choose (hπ₁ x)).1.2
    have hφ_mem : ∀ x, (x, φ x) ∈ G := by
      intro x
      have hspec : ((Classical.choose (hπ₁ x)).1.1) = x := Classical.choose_spec (hπ₁ x)
      have hG := (Classical.choose (hπ₁ x)).2
      have hpair : (Classical.choose (hπ₁ x)).1 = (x, φ x) := Prod.ext hspec rfl
      rwa [hpair] at hG
    have hφ_graph : ∀ x y, (x, y) ∈ G → y = φ x ∨ y = -φ x := by
      intro x y hxy
      have hdiff : ((1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod p)), (φ x)⁻¹ * y) ∈ G := by
        have heq : ((1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod p)), (φ x)⁻¹ * y) =
            (x, φ x)⁻¹ * (x, y) := by ext <;> simp
        rw [heq]; exact mul_mem (inv_mem (hφ_mem x)) hxy
      rcases hCenter ((φ x)⁻¹ * y) hdiff with h1 | hm1
      · left
        calc y = φ x * ((φ x)⁻¹ * y) := by group
          _ = φ x := by rw [h1, mul_one]
      · right
        calc y = φ x * ((φ x)⁻¹ * y) := by group
          _ = φ x * (-1) := by rw [hm1]
          _ = -φ x := sl2_mul_neg_one (φ x)
    have hφ_hom : ∀ x₁ x₂, φ (x₁ * x₂) = φ x₁ * φ x₂ ∨ φ (x₁ * x₂) = -(φ x₁ * φ x₂) := by
      intro x₁ x₂
      have hmul : (x₁ * x₂, φ x₁ * φ x₂) ∈ G := by
        have heq : (x₁ * x₂, φ x₁ * φ x₂) = (x₁, φ x₁) * (x₂, φ x₂) := rfl
        rw [heq]; exact mul_mem (hφ_mem x₁) (hφ_mem x₂)
      rcases hφ_graph (x₁ * x₂) (φ x₁ * φ x₂) hmul with hpos | hneg
      · exact Or.inl hpos.symm
      · right
        calc φ (x₁ * x₂) = -(-φ (x₁ * x₂)) := (sl2_neg_neg _).symm
          _ = -(φ x₁ * φ x₂) := by rw [← hneg]
    exact hNotGraph ⟨φ, hφ_hom, hφ_graph⟩
  rcases hWit with ⟨g₀, hg₀N, hne1, hnem1⟩
  have hN₂_top : N₂ = ⊤ := sl2_modp_proj_simple hp5 N₂ ⟨g₀, hg₀N, hne1, hnem1⟩
  refine ⟨⟨g₀, hne1, hnem1, hg₀N⟩, ?_⟩
  rw [Subgroup.eq_top_iff']
  rintro ⟨x, y⟩
  rcases hπ₁ x with ⟨⟨⟨x', y₀⟩, hx'G⟩, hx'⟩
  dsimp only at hx'
  rw [hx'] at hx'G
  have hy_ker : y₀⁻¹ * y ∈ N₂ := by rw [hN₂_top]; trivial
  have hpair_eq : (x, y) = (x, y₀) * (1, y₀⁻¹ * y) := by ext <;> simp
  rw [hpair_eq]
  exact mul_mem hx'G hy_ker

private def piSpikeHom (G : Type*) [Group G] {m : ℕ} (i : Fin m) : G →* (Fin m → G) where
  toFun s := Function.update (1 : Fin m → G) i s
  map_one' := by
    ext j; by_cases h : j = i
    · subst h; simp
    · simp [h]
  map_mul' a b := by
    ext j; by_cases h : j = i
    · subst h; simp
    · simp [h]

private theorem fin_pi_mem_of_spikes {G : Type*} [Group G] {m : ℕ}
    (H : Subgroup (Fin m → G))
    (hSpike : ∀ (i : Fin m) (s : G), Function.update (1 : Fin m → G) i s ∈ H) :
    H = ⊤ := by
  rw [Subgroup.eq_top_iff']
  intro f
  suffices hS : ∀ S : Finset (Fin m), (fun j : Fin m => if j ∈ S then f j else 1) ∈ H by
    simpa using hS Finset.univ
  intro S
  induction S using Finset.induction_on with
  | empty =>
    convert one_mem H with j
    simp
  | @insert a S ha ih =>
    have heq :
        (fun j : Fin m => if j ∈ insert a S then f j else 1) =
          Function.update (1 : Fin m → G) a (f a) *
            (fun j : Fin m => if j ∈ S then f j else 1) := by
      ext j
      by_cases hja : j = a
      · subst hja
        simp [ha]
      · simp [hja]
    rw [heq]
    exact mul_mem (hSpike a (f a)) ih

private theorem sl2_step_ker_comm {p k : ℕ} (hp0 : 0 < p) (hk1 : 1 ≤ k)
    (x y : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ (k + 1))))
    (hx : modPPowTransition p k (k + 1) (Nat.le_succ k) x = 1)
    (hy : modPPowTransition p k (k + 1) (Nat.le_succ k) y = 1) :
    x * y * x⁻¹ * y⁻¹ = 1 := by
  let R := ZMod (p ^ (k + 1))
  let pk : R := ((p ^ k : ℕ) : R)
  have hpk_sq : pk * pk = 0 := by
    dsimp only [pk]
    rw [← Nat.cast_mul, ← pow_add]
    exact zmod_ppow_zero_of_le p (k + 1) (k + k) (by omega)
  have hdecomp : ∀ z : Matrix.SpecialLinearGroup (Fin 2) R,
      modPPowTransition p k (k + 1) (Nat.le_succ k) z = 1 →
      ∃ a b c d : R, z.1 = !![1 + pk * a, pk * b; pk * c, 1 + pk * d] := by
    intro z hz
    let φ := ZMod.castHom (pow_dvd_pow p (Nat.le_succ k)) (ZMod (p ^ k))
    have h00 : φ (z.1 0 0 - 1) = 0 := by
      rw [map_sub, map_one]
      have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ k)) => M.1 0 0) hz
      rw [modPPowTransition_apply, sl2_one_apply] at h
      simp only [Matrix.one_apply_eq] at h
      exact sub_eq_zero.mpr h
    have h01 : φ (z.1 0 1) = 0 := by
      have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ k)) => M.1 0 1) hz
      rw [modPPowTransition_apply, sl2_one_apply] at h
      simpa only [Matrix.one_apply_ne (by decide : (0 : Fin 2) ≠ 1)] using h
    have h10 : φ (z.1 1 0) = 0 := by
      have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ k)) => M.1 1 0) hz
      rw [modPPowTransition_apply, sl2_one_apply] at h
      simpa only [Matrix.one_apply_ne (by decide : (1 : Fin 2) ≠ 0)] using h
    have h11 : φ (z.1 1 1 - 1) = 0 := by
      rw [map_sub, map_one]
      have h := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ k)) => M.1 1 1) hz
      rw [modPPowTransition_apply, sl2_one_apply] at h
      simp only [Matrix.one_apply_eq] at h
      exact sub_eq_zero.mpr h
    rcases zmod_ker_step_decomp hp0 hk1 (z.1 0 0 - 1) h00 with ⟨qa, _, hka⟩
    rcases zmod_ker_step_decomp hp0 hk1 (z.1 0 1) h01 with ⟨qb, _, hkb⟩
    rcases zmod_ker_step_decomp hp0 hk1 (z.1 1 0) h10 with ⟨qc, _, hkc⟩
    rcases zmod_ker_step_decomp hp0 hk1 (z.1 1 1 - 1) h11 with ⟨qd, _, hkd⟩
    refine ⟨qa, qb, qc, qd, ?_⟩
    have hpk_pow : (p : R) ^ k = pk := by dsimp only [pk]; push_cast; rfl
    ext i j
    fin_cases i <;> fin_cases j <;> simp [hkb, hkc, hpk_pow]
    · dsimp only [pk] at hka ⊢; push_cast at hka; rw [hpk_pow] at hka; linear_combination hka
    · dsimp only [pk] at hkd ⊢; push_cast at hkd; rw [hpk_pow] at hkd; linear_combination hkd
  rcases hdecomp x hx with ⟨ax, bx, cx, dx, hx_mat⟩
  rcases hdecomp y hy with ⟨ay, by_, cy, dy, hy_mat⟩
  have hcomm : x * y = y * x := by
    ext i j
    change (x.1 * y.1) i j = (y.1 * x.1) i j
    rw [hx_mat, hy_mat]
    fin_cases i <;> fin_cases j <;> simp
    · calc
        (1 + pk * ax) * (1 + pk * ay) + pk * bx * (pk * cy)
          = 1 + pk * (ax + ay) + (pk * pk) * (ax * ay + bx * cy) := by ring
        _ = 1 + pk * (ax + ay) := by rw [hpk_sq]; ring
        _ = 1 + pk * (ay + ax) + (pk * pk) * (ay * ax + by_ * cx) := by rw [hpk_sq]; ring
        _ = (1 + pk * ay) * (1 + pk * ax) + pk * by_ * (pk * cx) := by ring
    · calc
        (1 + pk * ax) * (pk * by_) + pk * bx * (1 + pk * dy)
          = pk * (by_ + bx) + (pk * pk) * (ax * by_ + bx * dy) := by ring
        _ = pk * (by_ + bx) := by rw [hpk_sq]; ring
        _ = pk * (bx + by_) + (pk * pk) * (ay * bx + by_ * dx) := by rw [hpk_sq]; ring
        _ = (1 + pk * ay) * (pk * bx) + pk * by_ * (1 + pk * dx) := by ring
    · calc
        pk * cx * (1 + pk * ay) + (1 + pk * dx) * (pk * cy)
          = pk * (cx + cy) + (pk * pk) * (cx * ay + dx * cy) := by ring
        _ = pk * (cx + cy) := by rw [hpk_sq]; ring
        _ = pk * (cy + cx) + (pk * pk) * (cy * ax + dy * cx) := by rw [hpk_sq]; ring
        _ = pk * cy * (1 + pk * ax) + (1 + pk * dy) * (pk * cx) := by ring
    · calc
        pk * cx * (pk * by_) + (1 + pk * dx) * (1 + pk * dy)
          = 1 + pk * (dx + dy) + (pk * pk) * (cx * by_ + dx * dy) := by ring
        _ = 1 + pk * (dx + dy) := by rw [hpk_sq]; ring
        _ = 1 + pk * (dy + dx) + (pk * pk) * (cy * bx + dy * dx) := by rw [hpk_sq]; ring
        _ = pk * cy * (pk * bx) + (1 + pk * dy) * (1 + pk * dx) := by ring
  rw [hcomm]
  group

private theorem sl2_mfactor_ppow_lift {p : ℕ} [Fact p.Prime] (hp5 : 5 ≤ p)
    (m n : ℕ) (_hm : 1 ≤ m) (hn : 1 ≤ n)
    (G_mn : Subgroup (Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n))))
    (hModP : ∀ f₀ : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
      ∃ g ∈ G_mn, ∀ i : Fin m, modPPowToModP p n hn (g i) = f₀ i) :
    G_mn = ⊤ := by
  have hp0 : 0 < p := by omega
  apply fin_pi_mem_of_spikes G_mn
  intro i
  have hStage : ∀ (k : ℕ) (hk1 : 1 ≤ k) (hkn : k ≤ n),
      ∀ s : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
        ∃ g ∈ G_mn, modPPowToModP p n hn (g i) = s ∧
          ∀ j : Fin m, j ≠ i → modPPowTransition p k n hkn (g j) = 1 := by
    intro k hk1
    induction k, hk1 using Nat.le_induction with
    | base =>
      intro h1n s
      rcases hModP (Function.update (1 : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) i s) with
        ⟨g, hgG, hgs⟩
      refine ⟨g, hgG, by simpa using hgs i, ?_⟩
      intro j hji
      have hj : modPPowToModP p n hn (g j) = 1 := by simpa [hji] using hgs j
      have hinj1 : Function.Injective (modPPowToModP p 1 (le_refl 1)) := by
        intro x y hxy
        ext r c
        have hentry : (ZMod.castHom (dvd_pow_self p (Nat.ne_of_gt (Nat.lt_of_lt_of_le Nat.zero_lt_one (le_refl 1)))) (ZMod p)) (x.1 r c) =
            (ZMod.castHom (dvd_pow_self p (Nat.ne_of_gt (Nat.lt_of_lt_of_le Nat.zero_lt_one (le_refl 1)))) (ZMod p)) (y.1 r c) := by
          have h0 := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod p) => M.1 r c) hxy
          rwa [modPPowToModP_apply, modPPowToModP_apply] at h0
        haveI : NeZero (p ^ 1) := ⟨Nat.ne_of_gt (pow_pos hp0 1)⟩
        have hlt_x : (x.1 r c).val < p := by simpa [pow_one] using ZMod.val_lt (x.1 r c)
        have hlt_y : (y.1 r c).val < p := by simpa [pow_one] using ZMod.val_lt (y.1 r c)
        have hx_c : ((x.1 r c).val : ZMod (p ^ 1)) = x.1 r c := ZMod.natCast_zmod_val _
        have hy_c : ((y.1 r c).val : ZMod (p ^ 1)) = y.1 r c := ZMod.natCast_zmod_val _
        rw [← hx_c, ← hy_c, map_natCast, map_natCast] at hentry
        have hv := congrArg ZMod.val hentry
        rw [ZMod.val_natCast, ZMod.val_natCast, Nat.mod_eq_of_lt hlt_x, Nat.mod_eq_of_lt hlt_y] at hv
        rw [← hx_c, ← hy_c, hv]
      apply hinj1
      rw [modPPow_comp_transition p 1 n (le_refl 1) hn h1n (g j), hj, map_one]
    | succ k hk1 ih =>
      intro hk1n
      have hkn : k ≤ n := Nat.le_of_succ_le hk1n
      let Sub_k1 : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) :=
        { carrier := {s | ∃ g ∈ G_mn, modPPowToModP p n hn (g i) = s ∧
            ∀ j : Fin m, j ≠ i → modPPowTransition p (k + 1) n hk1n (g j) = 1}
          mul_mem' := fun {a b} ⟨ga, hgaG, hgai, hgaj⟩ ⟨gb, hgbG, hgbi, hgbj⟩ =>
            ⟨ga * gb, mul_mem hgaG hgbG, by simp [hgai, hgbi],
              fun j hji => by simp [map_mul, hgaj j hji, hgbj j hji]⟩
          one_mem' := ⟨1, one_mem G_mn, by simp, fun _ _ => by simp⟩
          inv_mem' := fun {a} ⟨ga, hgaG, hgai, hgaj⟩ =>
            ⟨ga⁻¹, inv_mem hgaG, by simp [hgai],
              fun j hji => by simp [map_inv, hgaj j hji]⟩ }
      have hSub_top : Sub_k1 = ⊤ := by
        apply top_unique
        rw [← sl2_field_elem_eq_top (ZMod p), sl2ElemSubgroup, Subgroup.closure_le]
        intro s hs
        rcases sl2_modp_every_transvection_is_commutator hp5 with ⟨h12, h21⟩
        have hcomm_mem : ∀ x y : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
            x * y * x⁻¹ * y⁻¹ ∈ Sub_k1 := by
          intro x y
          rcases ih hkn x with ⟨gx, hgxG, hgxi, hgxj⟩
          rcases ih hkn y with ⟨gy, hgyG, hgyi, hgyj⟩
          refine ⟨gx * gy * gx⁻¹ * gy⁻¹,
            mul_mem (mul_mem (mul_mem hgxG hgyG) (inv_mem hgxG)) (inv_mem hgyG),
            by simp [hgxi, hgyi], ?_⟩
          intro j hji
          let xbar := modPPowTransition p (k + 1) n hk1n (gx j)
          let ybar := modPPowTransition p (k + 1) n hk1n (gy j)
          have htrans_comp : ∀ z : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)),
              modPPowTransition p k (k + 1) (Nat.le_succ k)
                (modPPowTransition p (k + 1) n hk1n z) =
              modPPowTransition p k n hkn z := by
            intro z
            have hrh :
                (ZMod.castHom (pow_dvd_pow p (Nat.le_succ k)) (ZMod (p ^ k))).comp
                  (ZMod.castHom (pow_dvd_pow p hk1n) (ZMod (p ^ (k + 1)))) =
                ZMod.castHom (pow_dvd_pow p hkn) (ZMod (p ^ k)) := zmod_ringHom_eq _ _
            ext r c
            exact RingHom.congr_fun hrh (z.1 r c)
          have hx1 : modPPowTransition p k (k + 1) (Nat.le_succ k) xbar = 1 := by
            dsimp only [xbar]; rw [htrans_comp]; exact hgxj j hji
          have hy1 : modPPowTransition p k (k + 1) (Nat.le_succ k) ybar = 1 := by
            dsimp only [ybar]; rw [htrans_comp]; exact hgyj j hji
          change modPPowTransition p (k + 1) n hk1n (gx j * gy j * (gx j)⁻¹ * (gy j)⁻¹) = 1
          rw [map_mul, map_mul, map_mul, map_inv, map_inv]
          exact sl2_step_ker_comm hp0 hk1 xbar ybar hx1 hy1
        rcases hs with ⟨a, rfl⟩ | ⟨b, rfl⟩
        · rcases h12 a with ⟨x, y, hxy⟩; rw [← hxy]; exact hcomm_mem x y
        · rcases h21 b with ⟨x, y, hxy⟩; rw [← hxy]; exact hcomm_mem x y
      intro s
      have hs : s ∈ Sub_k1 := by rw [hSub_top]; trivial
      exact hs
  let H_i : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n))) :=
    G_mn.comap (piSpikeHom (Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n))) i)
  have hHi_surj : Function.Surjective (fun h : H_i => modPPowToModP p n hn h.1) := by
    intro s
    rcases hStage n hn (le_refl n) s with ⟨g, hgG, hgi, hgj⟩
    have htrans_id : ∀ z : Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)),
        modPPowTransition p n n (le_refl n) z = z := by
      intro z
      ext r c
      exact
        RingHom.congr_fun (zmod_ringHom_eq (ZMod.castHom (pow_dvd_pow p (le_refl n)) (ZMod (p ^ n)))
          (RingHom.id (ZMod (p ^ n)))) (z.1 r c)
    have hg_spike : g = Function.update (1 : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n))) i (g i) := by
      funext j
      by_cases hji : j = i
      · subst hji; simp
      · rw [Function.update_of_ne hji, Pi.one_apply]
        have h1 := hgj j hji
        rwa [htrans_id] at h1
    have hgi_mem : g i ∈ H_i := by
      change Function.update (1 : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n))) i (g i) ∈ G_mn
      rwa [← hg_spike]
    exact ⟨⟨g i, hgi_mem⟩, hgi⟩
  have hHi_top : H_i = ⊤ := sl2_mod_ppow_frattini hp5 n hn H_i hHi_surj
  intro s
  have hs : s ∈ H_i := by rw [hHi_top]; trivial
  exact hs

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
  refine ⟨fun F _ => sl2_field_elem_eq_top F, ?_, ?_⟩
  · intro p _ hp5
    refine ⟨fun N _ hW => sl2_modp_proj_simple hp5 N hW,
      fun G h1 h2 hNG => goursat_sl2_pair_dichotomy hp5 G h1 h2 hNG,
      ?_,
      fun m n hm hn G_mn hMod => sl2_mfactor_ppow_lift hp5 m n hm hn G_mn hMod,
      ?_⟩
    · -- `m`-factor Ribet–Goursat via coordinate-erasure `Finset` induction
      intro m _hm G_m hSurj1 hPairNG
      apply fin_pi_mem_of_spikes G_m
      intro i
      have hPairTop : ∀ j : Fin m, i ≠ j → G_m.map (pairProjHom i j) = ⊤ := by
        intro j hij
        refine (goursat_sl2_pair_dichotomy hp5 (G_m.map (pairProjHom i j)) ?_ ?_ (hPairNG i j hij)).2
        · intro u
          rcases hSurj1 i u with ⟨g, hgG, hgu⟩
          exact ⟨⟨(g i, g j), Subgroup.mem_map_of_mem _ hgG⟩, hgu⟩
        · intro v
          rcases hSurj1 j v with ⟨g, hgG, hgv⟩
          exact ⟨⟨(g i, g j), Subgroup.mem_map_of_mem _ hgG⟩, hgv⟩
      -- Show by Finset induction on `S ⊆ univ \ {i}` that we can zero out all coordinates in `S`
      have hKill : ∀ (S : Finset (Fin m)), i ∉ S →
          ∀ s : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
            ∃ g ∈ G_m, g i = s ∧ ∀ k ∈ S, g k = 1 := by
        intro S
        induction S using Finset.induction_on with
        | empty =>
          intro _ s
          rcases hSurj1 i s with ⟨g, hgG, hgi⟩
          exact ⟨g, hgG, hgi, fun _ hk => False.elim (Finset.notMem_empty _ hk)⟩
        | @insert j S hjS ih =>
          intro hi_ins
          have hji : j ≠ i := fun h => hi_ins (h ▸ Finset.mem_insert_self j S)
          have hij : i ≠ j := hji.symm
          have hiS : i ∉ S := fun h => hi_ins (Finset.mem_insert_of_mem h)
          let SubS : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) :=
            { carrier := {s | ∃ g ∈ G_m, g i = s ∧ ∀ k ∈ insert j S, g k = 1}
              mul_mem' := fun {a b} ⟨ga, hgaG, hgai, hgak⟩ ⟨gb, hgbG, hgbi, hgbk⟩ =>
                ⟨ga * gb, mul_mem hgaG hgbG, by simp [hgai, hgbi],
                  fun k hk => by simp [hgak k hk, hgbk k hk]⟩
              one_mem' := ⟨1, one_mem G_m, rfl, fun _ _ => rfl⟩
              inv_mem' := fun {a} ⟨ga, hgaG, hgai, hgak⟩ =>
                ⟨ga⁻¹, inv_mem hgaG, by simp [hgai], fun k hk => by simp [hgak k hk]⟩ }
          have hSubS_top : SubS = ⊤ := by
            apply top_unique
            rw [← sl2_field_elem_eq_top (ZMod p), sl2ElemSubgroup, Subgroup.closure_le]
            intro s hs
            rcases sl2_modp_every_transvection_is_commutator hp5 with ⟨h12, h21⟩
            have hcomm : ∀ x y : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
                x * y * x⁻¹ * y⁻¹ ∈ SubS := by
              intro x y
              rcases ih hiS x with ⟨gx, hgxG, hgxi, hgxS⟩
              have hy_pair : (y, (1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod p))) ∈
                  G_m.map (pairProjHom i j) := by
                rw [hPairTop j hij]; trivial
              rcases Subgroup.mem_map.mp hy_pair with ⟨hy, hhyG, hhy_ij⟩
              have hhyi : hy i = y := congrArg Prod.fst hhy_ij
              have hhyj : hy j = 1 := congrArg Prod.snd hhy_ij
              refine ⟨gx * hy * gx⁻¹ * hy⁻¹,
                mul_mem (mul_mem (mul_mem hgxG hhyG) (inv_mem hgxG)) (inv_mem hhyG),
                by simp [hgxi, hhyi], ?_⟩
              intro k hk
              rcases Finset.mem_insert.mp hk with rfl | hkS
              · change gx k * hy k * (gx k)⁻¹ * (hy k)⁻¹ = 1
                rw [hhyj]; group
              · change gx k * hy k * (gx k)⁻¹ * (hy k)⁻¹ = 1
                rw [hgxS k hkS]; group
            rcases hs with ⟨a, rfl⟩ | ⟨b, rfl⟩
            · rcases h12 a with ⟨x, y, hxy⟩; rw [← hxy]; exact hcomm x y
            · rcases h21 b with ⟨x, y, hxy⟩; rw [← hxy]; exact hcomm x y
          intro s
          have hs : s ∈ SubS := by rw [hSubS_top]; trivial
          exact hs
      intro s
      rcases hKill (Finset.univ.erase i) (Finset.notMem_erase i Finset.univ) s with
        ⟨g, hgG, hgi, hgk⟩
      have hg_eq : Function.update (1 : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) i s = g := by
        ext k
        by_cases hki : k = i
        · subst hki; simp [hgi]
        · simp [hki, hgk k (Finset.mem_erase.mpr ⟨hki, Finset.mem_univ k⟩)]
      rwa [hg_eq]
    · -- `GL₂(ℤ/pⁿℤ)^m` equal-determinant fiber product
      intro m n hm hn G_gl hEqDet hModP
      let sl2PiHom : (Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n))) →*
          (Fin m → Matrix.GeneralLinearGroup (Fin 2) (ZMod (p ^ n))) :=
        { toFun := fun f i => sl2ToGL2 (f i)
          map_one' := by funext i; exact map_one sl2ToGL2
          map_mul' := fun f₁ f₂ => by funext i; exact map_mul sl2ToGL2 (f₁ i) (f₂ i) }
      let G_mn := G_gl.comap sl2PiHom
      have hGmn_modp : ∀ f₀ : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
          ∃ g ∈ G_mn, ∀ i : Fin m, modPPowToModP p n hn (g i) = f₀ i := by
        let Im := G_mn.map
          { toFun := fun f i => modPPowToModP p n hn (f i)
            map_one' := by funext i; exact map_one (modPPowToModP p n hn)
            map_mul' := fun f₁ f₂ => by funext i; exact map_mul (modPPowToModP p n hn) (f₁ i) (f₂ i) }
        have hIm_top : Im = ⊤ := by
          apply fin_pi_mem_of_spikes Im
          intro i
          let Sub_i : Subgroup (Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) :=
            Im.comap (piSpikeHom (Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) i)
          have hSubi_top : Sub_i = ⊤ := by
            apply top_unique
            rw [← sl2_field_elem_eq_top (ZMod p), sl2ElemSubgroup, Subgroup.closure_le]
            intro s hs
            rcases sl2_modp_every_transvection_is_commutator hp5 with ⟨h12, h21⟩
            have hcomm : ∀ x y : Matrix.SpecialLinearGroup (Fin 2) (ZMod p),
                x * y * x⁻¹ * y⁻¹ ∈ Sub_i := by
              intro x y
              let fx := Function.update (1 : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) i x
              let fy := Function.update (1 : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) i y
              rcases hModP fx with ⟨gx, hgxG, hgx⟩
              rcases hModP fy with ⟨gy, hgyG, hgy⟩
              have hcG : gx * gy * gx⁻¹ * gy⁻¹ ∈ G_gl :=
                mul_mem (mul_mem (mul_mem hgxG hgyG) (inv_mem hgxG)) (inv_mem hgyG)
              let sc : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)) :=
                fun j => Classical.choose (gl2_commutator_in_sl2 (gx j) (gy j))
              have hsc_eq : ∀ j : Fin m, sl2ToGL2 (sc j) = gx j * gy j * (gx j)⁻¹ * (gy j)⁻¹ :=
                fun j => Classical.choose_spec (gl2_commutator_in_sl2 (gx j) (gy j))
              have hsc_mem : sc ∈ G_mn := by
                change sl2PiHom sc ∈ G_gl
                have heq : sl2PiHom sc = gx * gy * gx⁻¹ * gy⁻¹ := by
                  ext j r c
                  change (sl2ToGL2 (sc j)).1 r c = (gx j * gy j * (gx j)⁻¹ * (gy j)⁻¹).1 r c
                  rw [hsc_eq j]
                rwa [heq]
              change Function.update (1 : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) i (x * y * x⁻¹ * y⁻¹) ∈ Im
              refine ⟨sc, hsc_mem, ?_⟩
              ext j r c
              have hmat : (modPPowToModP p n hn (sc j)).1 =
                  gl2ModPPowMatrix p n hn (sl2ToGL2 (sc j)) := rfl
              have hinv_x := gl2ModPPowMatrix_inv_of_sl2 p n hn (gx j) (fx j) (hgx j)
              have hinv_y := gl2ModPPowMatrix_inv_of_sl2 p n hn (gy j) (fy j) (hgy j)
              have hmul_j : gl2ModPPowMatrix p n hn (gx j * gy j * (gx j)⁻¹ * (gy j)⁻¹) =
                  (fx j).1 * (fy j).1 * ((fx j)⁻¹).1 * ((fy j)⁻¹).1 := by
                rw [gl2ModPPowMatrix_mul, gl2ModPPowMatrix_mul, gl2ModPPowMatrix_mul,
                  hgx j, hgy j, hinv_x, hinv_y]
              have hupd :
                  fx j * fy j * (fx j)⁻¹ * (fy j)⁻¹ =
                    Function.update (1 : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod p)) i
                      (x * y * x⁻¹ * y⁻¹) j := by
                dsimp only [fx, fy]
                by_cases hji : j = i
                · subst hji; simp
                · simp [hji]
              change (modPPowToModP p n hn (sc j)).1 r c = _
              rw [hmat, hsc_eq j, hmul_j]
              exact congrFun (congrFun (congrArg Subtype.val hupd) r) c
            rcases hs with ⟨a, rfl⟩ | ⟨b, rfl⟩
            · rcases h12 a with ⟨x, y, hxy⟩; rw [← hxy]; exact hcomm x y
            · rcases h21 b with ⟨x, y, hxy⟩; rw [← hxy]; exact hcomm x y
          intro s
          have hs : s ∈ Sub_i := by rw [hSubi_top]; trivial
          exact hs
        intro f₀
        have hf₀ : f₀ ∈ Im := by rw [hIm_top]; trivial
        rcases Subgroup.mem_map.mp hf₀ with ⟨g, hgG, hgf⟩
        exact ⟨g, hgG, fun i => congrFun hgf i⟩
      have hGmn_top : G_mn = ⊤ := sl2_mfactor_ppow_lift hp5 m n hm hn G_mn hGmn_modp
      have hSL_in : ∀ f : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)),
          (fun i => sl2ToGL2 (f i)) ∈ G_gl := by
        intro f
        have : f ∈ G_mn := by rw [hGmn_top]; trivial
        exact this
      refine ⟨hSL_in, ?_⟩
      intro A
      refine ⟨fun hA => ⟨hEqDet A hA, ⟨A, hA, fun _ => rfl⟩⟩, ?_⟩
      rintro ⟨_, ⟨B, hBG, hAB⟩⟩
      let C := B⁻¹ * A
      have hC_det : ∀ i : Fin m, (C i).1.det = 1 := by
        intro i
        have hBB : ((B i)⁻¹ * B i).1.det = 1 := by simp
        change (((B i)⁻¹).1 * (A i).1).det = 1
        rw [Matrix.det_mul, hAB i, ← Matrix.det_mul]
        exact hBB
      let sC : Fin m → Matrix.SpecialLinearGroup (Fin 2) (ZMod (p ^ n)) :=
        fun i => ⟨(C i).1, hC_det i⟩
      have hsC_eq : (fun i => sl2ToGL2 (sC i)) = C := by ext i r c; rfl
      have hCG : C ∈ G_gl := by rw [← hsC_eq]; exact hSL_in sC
      have hA_eq : A = B * C := by dsimp only [C]; group
      rw [hA_eq]
      exact mul_mem hBG hCG
  · -- Explicit Diagonal Sharpness `sl2DiagonalSubgroup (ZMod 5)`
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · intro g; exact ⟨⟨(g, g), rfl⟩, rfl⟩
    · intro g; exact ⟨⟨(g, g), rfl⟩, rfl⟩
    · refine ⟨id, fun _ _ => Or.inl rfl, ?_⟩
      intro x y hxy
      change x = y at hxy
      exact Or.inl hxy.symm
    · intro hmem
      change (1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod 5)) = sl2Transvection12 1 at hmem
      have hv := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod 5) => M.1 0 1) hmem
      revert hv; decide
    · intro htop
      have hmem : ((1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod 5)), sl2Transvection12 1) ∈
          sl2DiagonalSubgroup (ZMod 5) := by rw [htop]; trivial
      change (1 : Matrix.SpecialLinearGroup (Fin 2) (ZMod 5)) = sl2Transvection12 1 at hmem
      have hv := congrArg (fun M : Matrix.SpecialLinearGroup (Fin 2) (ZMod 5) => M.1 0 1) hmem
      revert hv; decide

-- Proof of Theorem 3
-- ============================================================================

private theorem intSupNorm_pos {d : ℕ} {k : Fin d → ℤ} (hk : k ≠ 0) :
    1 ≤ intSupNorm k := by
  have ⟨i, hi⟩ : ∃ i : Fin d, k i ≠ 0 := Function.ne_iff.mp hk
  have h1 : 1 ≤ (k i).natAbs := Nat.one_le_iff_ne_zero.mpr (Int.natAbs_ne_zero.mpr hi)
  exact le_trans h1 (Finset.le_sup (f := fun j => (k j).natAbs) (Finset.mem_univ i))

private theorem intSupNorm_pos_real {d : ℕ} {k : Fin d → ℤ} (hk : k ≠ 0) :
    0 < (intSupNorm k : ℝ) := by
  have h1 : (1 : ℝ) ≤ (intSupNorm k : ℝ) := by exact_mod_cast intSupNorm_pos hk
  linarith

private theorem fold_min_props {α : Type*} [DecidableEq α] (S : Finset α) (b : ℝ) (f : α → ℝ) :
    (0 < b → (∀ x ∈ S, 0 < f x) → 0 < S.fold min b f) ∧
    S.fold min b f ≤ b ∧
    (∀ x ∈ S, S.fold min b f ≤ f x) := by
  induction S using Finset.induction_on with
  | empty =>
    simp
  | @insert a S ha ih =>
    rcases ih with ⟨ih_pos, ih_b, ih_mem⟩
    rw [Finset.fold_insert ha]
    refine ⟨?_, ?_, ?_⟩
    · intro hb hf
      exact lt_min (hf a (Finset.mem_insert_self a S))
        (ih_pos hb (fun x hx => hf x (Finset.mem_insert_of_mem hx)))
    · exact le_trans (min_le_right _ _) ih_b
    · intro x hx
      rcases Finset.mem_insert.mp hx with rfl | hxS
      · exact min_le_left _ _
      · exact le_trans (min_le_right _ _) (ih_mem x hxS)

private theorem nearestIntDist_spec {d : ℕ} (α : Fin d → ℝ) (k : Fin d → ℤ) :
    nearestIntDist α k ≤ 1 / 2 ∧
    (∃ k₀ : ℤ, nearestIntDist α k = |inhomResonance α k₀ k|) ∧
    (∀ k₀ : ℤ, nearestIntDist α k ≤ |inhomResonance α k₀ k|) := by
  let x : ℝ := ∑ i : Fin d, (k i : ℝ) * α i
  let n₀ : ℤ := Int.floor (x + 1 / 2)
  have hle : (n₀ : ℝ) ≤ x + 1 / 2 := Int.floor_le (x + 1 / 2)
  have hlt : x + 1 / 2 < (n₀ : ℝ) + 1 := Int.lt_floor_add_one (x + 1 / 2)
  have habs : |(-(n₀ : ℝ)) + x| ≤ 1 / 2 := abs_le.mpr ⟨by linarith, by linarith⟩
  have hdef : nearestIntDist α k = |(-(n₀ : ℝ)) + x| := rfl
  refine ⟨by simpa [hdef] using habs, ⟨-n₀, by simp [nearestIntDist, inhomResonance, x, n₀]⟩, ?_⟩
  intro k₀
  by_cases hk : k₀ = -n₀
  · subst hk
    simp [nearestIntDist, inhomResonance, x, n₀]
  · have hnz : k₀ + n₀ ≠ 0 := by omega
    have h1_nat : 1 ≤ (k₀ + n₀).natAbs :=
      Nat.one_le_iff_ne_zero.mpr (Int.natAbs_ne_zero.mpr hnz)
    have h1_real : (1 : ℝ) ≤ |((k₀ + n₀ : ℤ) : ℝ)| := by
      have hcast : ((1 : ℕ) : ℝ) ≤ (((k₀ + n₀).natAbs : ℕ) : ℝ) := Nat.cast_le.mpr h1_nat
      simpa [Int.cast_abs] using hcast
    have hdiff : ((k₀ + n₀ : ℤ) : ℝ) = ((k₀ : ℝ) + x) - ((-(n₀ : ℝ)) + x) := by
      push_cast; ring
    have htri : |((k₀ + n₀ : ℤ) : ℝ)| ≤ |(k₀ : ℝ) + x| + |(-(n₀ : ℝ)) + x| := by
      rw [hdiff]
      exact abs_sub _ _
    have hhalf : (1 / 2 : ℝ) ≤ |(k₀ : ℝ) + x| := by linarith
    calc
      nearestIntDist α k ≤ 1 / 2 := by simpa [hdef] using habs
      _ ≤ |(k₀ : ℝ) + x| := hhalf
      _ = |inhomResonance α k₀ k| := rfl

private theorem norm_exp_two_pi_I_sub_one (x : ℝ) :
    ‖Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (x : ℂ)) - 1‖ =
      2 * |Real.sin (Real.pi * x)| := by
  let θ : ℝ := Real.pi * x
  have hfactor :
      Complex.exp (2 * (Real.pi : ℂ) * Complex.I * (x : ℂ)) - 1 =
        Complex.exp ((θ : ℂ) * Complex.I) *
          (Complex.exp ((θ : ℂ) * Complex.I) - Complex.exp (-(θ : ℂ) * Complex.I)) := by
    rw [mul_sub, ← Complex.exp_add, ← Complex.exp_add]
    have h1 : (θ : ℂ) * Complex.I + (θ : ℂ) * Complex.I =
        2 * (Real.pi : ℂ) * Complex.I * (x : ℂ) := by
      simp [θ]; ring
    have h2 : (θ : ℂ) * Complex.I + -(θ : ℂ) * Complex.I = 0 := by ring
    rw [h1, h2, Complex.exp_zero]
  have hsin :
      Complex.exp ((θ : ℂ) * Complex.I) - Complex.exp (-(θ : ℂ) * Complex.I) =
        ((2 * Real.sin θ : ℝ) : ℂ) * Complex.I := by
    have hpos : Complex.exp ((θ : ℂ) * Complex.I) =
        (Real.cos θ : ℂ) + (Real.sin θ : ℂ) * Complex.I := by
      simpa using Complex.exp_ofReal_mul_I θ
    have hneg : Complex.exp (-(θ : ℂ) * Complex.I) =
        (Real.cos (-θ) : ℂ) + (Real.sin (-θ) : ℂ) * Complex.I := by
      have : -(θ : ℂ) * Complex.I = (((-θ : ℝ) : ℂ) * Complex.I) := by push_cast; ring
      rw [this]
      simpa using Complex.exp_ofReal_mul_I (-θ)
    rw [hpos, hneg, Real.cos_neg, Real.sin_neg]
    push_cast
    ring
  rw [hfactor, hsin, norm_mul, norm_mul, Complex.norm_exp_ofReal_mul_I, one_mul,
    Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs, abs_mul,
    abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2)]

private theorem sin_pi_lower_bound (x : ℝ) :
    ∃ k₀ : ℤ, 2 * |(k₀ : ℝ) + x| ≤ |Real.sin (Real.pi * x)| := by
  let n₀ : ℤ := Int.floor (x + 1 / 2)
  refine ⟨-n₀, ?_⟩
  let y : ℝ := (-(n₀ : ℝ)) + x
  have hle : (n₀ : ℝ) ≤ x + 1 / 2 := Int.floor_le (x + 1 / 2)
  have hlt : x + 1 / 2 < (n₀ : ℝ) + 1 := Int.lt_floor_add_one (x + 1 / 2)
  have hy_abs : |y| ≤ 1 / 2 := abs_le.mpr ⟨by linarith, by linarith⟩
  have hper : |Real.sin (Real.pi * y)| = |Real.sin (Real.pi * x)| := by
    have hshift : Real.pi * y = Real.pi * x - (n₀ : ℝ) * Real.pi := by
      simp [y]; ring
    rw [hshift, Real.sin_sub_int_mul_pi, abs_mul, abs_zpow, abs_neg, abs_one, one_zpow, one_mul]
  have hsin_abs : |Real.sin (Real.pi * y)| = Real.sin (Real.pi * |y|) := by
    rcases le_total 0 y with hy0 | hy0
    · rw [abs_of_nonneg hy0]
      have h0 : 0 ≤ Real.pi * y := mul_nonneg Real.pi_pos.le hy0
      have hpi : Real.pi * y ≤ Real.pi := by
        nlinarith [Real.pi_pos, hy_abs, abs_of_nonneg hy0]
      exact abs_of_nonneg (Real.sin_nonneg_of_nonneg_of_le_pi h0 hpi)
    · rw [abs_of_nonpos hy0]
      have hneg : Real.pi * y = -(Real.pi * (-y)) := by ring
      rw [hneg, Real.sin_neg, abs_neg]
      have h0 : 0 ≤ Real.pi * (-y) := mul_nonneg Real.pi_pos.le (neg_nonneg.mpr hy0)
      have hpi : Real.pi * (-y) ≤ Real.pi := by
        have : -y ≤ 1 / 2 := by simpa [abs_of_nonpos hy0] using hy_abs
        nlinarith [Real.pi_pos, this]
      exact abs_of_nonneg (Real.sin_nonneg_of_nonneg_of_le_pi h0 hpi)
  have h0 : 0 ≤ Real.pi * |y| := mul_nonneg Real.pi_pos.le (abs_nonneg y)
  have hpi2 : Real.pi * |y| ≤ Real.pi / 2 := by nlinarith [Real.pi_pos, hy_abs]
  have hjordan := Real.mul_le_sin h0 hpi2
  have hsimp : 2 / Real.pi * (Real.pi * |y|) = 2 * |y| := by
    field_simp [Real.pi_ne_zero]
  rw [hsimp] at hjordan
  rw [← hper, hsin_abs]
  exact hjordan

private theorem rpow_exp_cauchy_bound {x τ δ : ℝ} (hx : 0 < x) (hτ : 0 < τ) (hδ : 0 < δ) :
    x ^ τ * Real.exp (-δ * x) ≤ (τ / (Real.exp 1 * δ)) ^ τ := by
  let u : ℝ := δ * x / τ
  have hu : 0 < u := div_pos (mul_pos hδ hx) hτ
  have hexp1 : u ≤ Real.exp (u - 1) := by
    have h := Real.add_one_le_exp (u - 1)
    linarith
  have hrpow : u ^ τ ≤ (Real.exp (u - 1)) ^ τ :=
    Real.rpow_le_rpow hu.le hexp1 hτ.le
  have hexp_mul : (Real.exp (u - 1)) ^ τ = Real.exp (δ * x) * Real.exp (-τ) := by
    rw [← Real.exp_mul]
    have h1 : (u - 1) * τ = δ * x + (-τ) := by
      simp [u]
      field_simp [hτ.ne']
      ring
    rw [h1, Real.exp_add]
  rw [hexp_mul] at hrpow
  have hx_eq : x = u * (τ / δ) := by
    simp [u]
    field_simp [hτ.ne', hδ.ne']
  have hxr : x ^ τ = u ^ τ * (τ / δ) ^ τ := by
    conv_lhs => rw [hx_eq]
    exact Real.mul_rpow hu.le (div_pos hτ hδ).le
  have hstep : x ^ τ * Real.exp (-δ * x) ≤ Real.exp (-τ) * (τ / δ) ^ τ := by
    rw [hxr]
    have hcancel :
        ((Real.exp (δ * x) * Real.exp (-τ)) * Real.exp (-δ * x)) = Real.exp (-τ) := by
      have hcomm :
          (Real.exp (δ * x) * Real.exp (-τ)) * Real.exp (-δ * x) =
            (Real.exp (δ * x) * Real.exp (-δ * x)) * Real.exp (-τ) := by ring
      rw [hcomm, ← Real.exp_add]
      simp
    calc
      u ^ τ * (τ / δ) ^ τ * Real.exp (-δ * x)
        = (u ^ τ * Real.exp (-δ * x)) * (τ / δ) ^ τ := by ring
      _ ≤ ((Real.exp (δ * x) * Real.exp (-τ)) * Real.exp (-δ * x)) * (τ / δ) ^ τ := by
          gcongr
      _ = Real.exp (-τ) * (τ / δ) ^ τ := by rw [hcancel]
  have he_inv : Real.exp (-τ) = ((Real.exp 1)⁻¹) ^ τ := by
    rw [Real.inv_rpow (Real.exp_pos 1).le, ← Real.exp_mul, one_mul, Real.exp_neg]
  calc
    x ^ τ * Real.exp (-δ * x) ≤ Real.exp (-τ) * (τ / δ) ^ τ := hstep
    _ = ((Real.exp 1)⁻¹) ^ τ * (τ / δ) ^ τ := by rw [he_inv]
    _ = ((Real.exp 1)⁻¹ * (τ / δ)) ^ τ :=
        (Real.mul_rpow (inv_nonneg.mpr (Real.exp_pos 1).le) (div_pos hτ hδ).le).symm
    _ = (τ / (Real.exp 1 * δ)) ^ τ := by
        congr 1
        field_simp [(Real.exp_pos 1).ne', hδ.ne']

private theorem differentiable_finset_sum {ι : Type*} [DecidableEq ι] (S : Finset ι)
    (g : ι → ℂ → ℂ) (hg : ∀ i ∈ S, Differentiable ℂ (g i)) :
    Differentiable ℂ (fun w : ℂ => ∑ i ∈ S, g i w) := by
  induction S using Finset.induction_on with
  | empty =>
    simp
  | @insert a S ha ih =>
    have ha_d : Differentiable ℂ (g a) := hg a (Finset.mem_insert_self a S)
    have hS_d : Differentiable ℂ (fun w : ℂ => ∑ i ∈ S, g i w) :=
      ih (fun i hi => hg i (Finset.mem_insert_of_mem hi))
    have hadd : Differentiable ℂ (fun w : ℂ => g a w + ∑ i ∈ S, g i w) := ha_d.add hS_d
    convert hadd using 1
    ext w
    exact Finset.sum_insert ha

private theorem trig_div_core {d : ℕ} {α : Fin d → ℝ} {γ τ : ℝ}
    (hD : EffectiveDiophantineDatum d α γ τ) {k : Fin d → ℤ} (hk : k ≠ 0) :
    1 ≤ intSupNorm k ∧
    ‖trigSmallDivisor α k‖ =
      2 * |Real.sin (Real.pi * (∑ i : Fin d, (k i : ℝ) * α i))| ∧
    4 * γ * ((intSupNorm k : ℝ) ^ (-τ)) ≤ ‖trigSmallDivisor α k‖ ∧
    trigSmallDivisor α k ≠ 0 ∧
    ∀ vHat : (Fin d → ℤ) → ℂ,
      homologicalTrigCoeff α vHat k * trigSmallDivisor α k = vHat k := by
  rcases hD with ⟨_, hγ, _, hDioph⟩
  have hpos_nat : 1 ≤ intSupNorm k := intSupNorm_pos hk
  have hpos_real : 0 < (intSupNorm k : ℝ) := intSupNorm_pos_real hk
  have hsum_cast :
      (∑ i : Fin d, ((k i : ℝ) : ℂ) * (α i : ℂ)) =
        (((∑ i : Fin d, (k i : ℝ) * α i) : ℝ) : ℂ) := by
    push_cast; rfl
  have hnorm_eq :
      ‖trigSmallDivisor α k‖ =
        2 * |Real.sin (Real.pi * (∑ i : Fin d, (k i : ℝ) * α i))| := by
    unfold trigSmallDivisor
    rw [hsum_cast]
    exact norm_exp_two_pi_I_sub_one (∑ i : Fin d, (k i : ℝ) * α i)
  rcases sin_pi_lower_bound (∑ i : Fin d, (k i : ℝ) * α i) with ⟨k₀, hk₀⟩
  have hdioph_k := hDioph k₀ k hk
  have hlower : 4 * γ * ((intSupNorm k : ℝ) ^ (-τ)) ≤ ‖trigSmallDivisor α k‖ := by
    rw [hnorm_eq]
    have h1 : γ * ((intSupNorm k : ℝ) ^ (-τ)) ≤
        |(k₀ : ℝ) + ∑ i : Fin d, (k i : ℝ) * α i| := hdioph_k
    linarith
  have hne : trigSmallDivisor α k ≠ 0 := by
    intro h0
    rw [h0, norm_zero] at hlower
    have hrpow_pos : 0 < (intSupNorm k : ℝ) ^ (-τ) := Real.rpow_pos_of_pos hpos_real (-τ)
    have h4pos : 0 < 4 * γ * ((intSupNorm k : ℝ) ^ (-τ)) := by positivity
    linarith
  refine ⟨hpos_nat, hnorm_eq, hlower, hne, ?_⟩
  intro vHat
  unfold homologicalTrigCoeff
  rw [if_neg hk]
  exact div_mul_cancel₀ (vHat k) hne

private theorem mode_term_bound {d : ℕ} {α : Fin d → ℝ} {γ τ : ℝ}
    (hD : EffectiveDiophantineDatum d α γ τ) (vHat : (Fin d → ℤ) → ℂ)
    {k : Fin d → ℤ} (hk : k ≠ 0) (σ δ : ℝ) (hδ : 0 < δ) :
    ‖homologicalTrigCoeff α vHat k‖ * Real.exp ((σ - δ) * (intSupNorm k : ℝ)) ≤
      (4 * γ)⁻¹ * ((τ / (Real.exp 1 * δ)) ^ τ) *
        (‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ))) := by
  rcases hD with ⟨hd, hγ, hτ, hDioph⟩
  have hcore := trig_div_core ⟨hd, hγ, hτ, hDioph⟩ hk
  have hlower := hcore.2.2.1
  have hpos_x : 0 < (intSupNorm k : ℝ) := intSupNorm_pos_real hk
  have hrpow_neg_pos : 0 < (intSupNorm k : ℝ) ^ (-τ) := Real.rpow_pos_of_pos hpos_x (-τ)
  have h4pos : 0 < 4 * γ * ((intSupNorm k : ℝ) ^ (-τ)) := by positivity
  have hcoeff_le :
      ‖homologicalTrigCoeff α vHat k‖ ≤
        (4 * γ)⁻¹ * ‖vHat k‖ * ((intSupNorm k : ℝ) ^ τ) := by
    unfold homologicalTrigCoeff
    rw [if_neg hk, norm_div]
    have hdiv :
        ‖vHat k‖ / ‖trigSmallDivisor α k‖ ≤
          ‖vHat k‖ / (4 * γ * ((intSupNorm k : ℝ) ^ (-τ))) :=
      div_le_div_of_nonneg_left (norm_nonneg _) h4pos hlower
    have hrew :
        ‖vHat k‖ / (4 * γ * ((intSupNorm k : ℝ) ^ (-τ))) =
          (4 * γ)⁻¹ * ‖vHat k‖ * ((intSupNorm k : ℝ) ^ τ) := by
      rw [Real.rpow_neg hpos_x.le]
      field_simp [hγ.ne', (Real.rpow_pos_of_pos hpos_x τ).ne']
    exact le_trans hdiv (le_of_eq hrew)
  have hexp_split :
      Real.exp ((σ - δ) * (intSupNorm k : ℝ)) =
        Real.exp (-δ * (intSupNorm k : ℝ)) * Real.exp (σ * (intSupNorm k : ℝ)) := by
    rw [← Real.exp_add]
    congr 1; ring
  have hcauchy := rpow_exp_cauchy_bound hpos_x hτ hδ
  calc
    ‖homologicalTrigCoeff α vHat k‖ * Real.exp ((σ - δ) * (intSupNorm k : ℝ))
      ≤ ((4 * γ)⁻¹ * ‖vHat k‖ * ((intSupNorm k : ℝ) ^ τ)) *
          Real.exp ((σ - δ) * (intSupNorm k : ℝ)) := by gcongr
    _ = (4 * γ)⁻¹ * ‖vHat k‖ *
          (((intSupNorm k : ℝ) ^ τ) * Real.exp (-δ * (intSupNorm k : ℝ))) *
          Real.exp (σ * (intSupNorm k : ℝ)) := by
          rw [hexp_split]; ring
    _ ≤ (4 * γ)⁻¹ * ‖vHat k‖ * ((τ / (Real.exp 1 * δ)) ^ τ) *
          Real.exp (σ * (intSupNorm k : ℝ)) := by
          gcongr
    _ = (4 * γ)⁻¹ * ((τ / (Real.exp 1 * δ)) ^ τ) *
          (‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ))) := by ring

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
  refine ⟨?_, ?_, ?_⟩
  · -- Part 1: Threshold-to-explicitDiophantineGamma
    intro d hd α τ hτ B _ hLin hLarge
    have hfold := fold_min_props (nonZeroBoundedModes d B) 1
      (fun k => ((intSupNorm k : ℝ) ^ τ) * nearestIntDist α k)
    have hγ_pos : 0 < explicitDiophantineGamma α τ B := by
      apply hfold.1 zero_lt_one
      intro k hk
      have hk_ne : k ≠ 0 := (Finset.mem_filter.mp hk).2
      have hpos_r : 0 < (intSupNorm k : ℝ) ^ τ :=
        Real.rpow_pos_of_pos (intSupNorm_pos_real hk_ne) τ
      rcases (nearestIntDist_spec α k).2.1 with ⟨k₀, hk₀⟩
      have hdist_pos : 0 < nearestIntDist α k := by
        rw [hk₀]
        exact abs_pos.mpr (hLin k₀ k hk_ne)
      exact mul_pos hpos_r hdist_pos
    refine ⟨hγ_pos, hd, hγ_pos, hτ, ?_⟩
    intro k₀ k hk_ne
    have hpos_x : 0 < (intSupNorm k : ℝ) := intSupNorm_pos_real hk_ne
    have hrpow_neg_pos : 0 < (intSupNorm k : ℝ) ^ (-τ) := Real.rpow_pos_of_pos hpos_x (-τ)
    by_cases hgt : B < intSupNorm k
    · calc
        explicitDiophantineGamma α τ B * ((intSupNorm k : ℝ) ^ (-τ))
          ≤ 1 * ((intSupNorm k : ℝ) ^ (-τ)) :=
            mul_le_mul_of_nonneg_right hfold.2.1 hrpow_neg_pos.le
        _ = (intSupNorm k : ℝ) ^ (-τ) := one_mul _
        _ ≤ |inhomResonance α k₀ k| := hLarge k₀ k hgt
    · have hleB : intSupNorm k ≤ B := Nat.le_of_not_lt hgt
      have hmem : k ∈ nonZeroBoundedModes d B := by
        refine Finset.mem_filter.mpr ⟨Fintype.mem_piFinset.mpr ?_, hk_ne⟩
        intro i
        have hi_nat : (k i).natAbs ≤ B :=
          le_trans (Finset.le_sup (f := fun j => (k j).natAbs) (Finset.mem_univ i)) hleB
        have hi_abs : |k i| ≤ (B : ℤ) := by
          have : ((k i).natAbs : ℤ) ≤ (B : ℤ) := Int.ofNat_le.mpr hi_nat
          simpa [Int.natCast_natAbs] using this
        rcases abs_le.mp hi_abs with ⟨hl, hr⟩
        exact Finset.mem_Icc.mpr ⟨hl, hr⟩
      have hmin_k : explicitDiophantineGamma α τ B ≤
          ((intSupNorm k : ℝ) ^ τ) * nearestIntDist α k := hfold.2.2 k hmem
      have hcancel :
          (((intSupNorm k : ℝ) ^ τ) * nearestIntDist α k) * ((intSupNorm k : ℝ) ^ (-τ)) =
            nearestIntDist α k := by
        calc
          (((intSupNorm k : ℝ) ^ τ) * nearestIntDist α k) * ((intSupNorm k : ℝ) ^ (-τ))
            = nearestIntDist α k * (((intSupNorm k : ℝ) ^ τ) * ((intSupNorm k : ℝ) ^ (-τ))) := by
                ring
          _ = nearestIntDist α k * ((intSupNorm k : ℝ) ^ (τ + (-τ))) := by
                rw [← Real.rpow_add hpos_x]
          _ = nearestIntDist α k := by simp
      calc
        explicitDiophantineGamma α τ B * ((intSupNorm k : ℝ) ^ (-τ))
          ≤ (((intSupNorm k : ℝ) ^ τ) * nearestIntDist α k) * ((intSupNorm k : ℝ) ^ (-τ)) :=
              mul_le_mul_of_nonneg_right hmin_k hrpow_neg_pos.le
        _ = nearestIntDist α k := hcancel
        _ ≤ |inhomResonance α k₀ k| := (nearestIntDist_spec α k).2.2 k₀
  · -- Part 2: Trigonometric Small Divisor, Strip Fourier Solution & Cauchy Estimates
    intro d α γ τ hD
    refine ⟨fun k hk => trig_div_core hD hk, ?_, ?_⟩
    · intro vHat F σ δ N h0F hδ
      have hsum_bound :
          ∑ k ∈ F,
              ‖homologicalTrigCoeff α vHat k‖ * Real.exp ((σ - δ) * (intSupNorm k : ℝ)) ≤
            (4 * γ)⁻¹ * ((τ / (Real.exp 1 * δ)) ^ τ) *
              ∑ k ∈ F, ‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ)) := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum ?_
        intro k hkF
        have hk_ne : k ≠ 0 := by intro h0; subst h0; exact h0F hkF
        exact mode_term_bound hD vHat hk_ne σ δ hδ
      refine ⟨?_, ?_, ?_, hsum_bound, ?_⟩
      · -- Coordinate-wise complex differentiability
        intro z j
        unfold fourierTrigPoly
        refine differentiable_finset_sum F _ ?_
        intro k _
        have hlin : Differentiable ℂ
            (fun w : ℂ => ∑ i : Fin d, ((k i : ℝ) : ℂ) * Function.update z j w i) := by
          refine differentiable_finset_sum Finset.univ _ ?_
          intro i _
          by_cases hij : i = j
          · subst hij
            simpa [Function.update_self] using (differentiable_id.const_mul (((k i : ℝ) : ℂ)))
          · simpa [Function.update_of_ne hij] using
              (differentiable_const (((k i : ℝ) : ℂ) * z i))
        exact ((hlin.const_mul (2 * (Real.pi : ℂ) * Complex.I)).cexp).const_mul _
      · -- Exact cohomological difference equation u(z + α) - u(z) = v(z)
        intro z
        unfold fourierTrigPoly
        rw [← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl ?_
        intro k hkF
        have hk_ne : k ≠ 0 := by intro h0; subst h0; exact h0F hkF
        have hcore := trig_div_core hD hk_ne
        have hexp_add :
            2 * (Real.pi : ℂ) * Complex.I * (∑ i : Fin d, ((k i : ℝ) : ℂ) * (z i + (α i : ℂ))) =
              (2 * (Real.pi : ℂ) * Complex.I * (∑ i : Fin d, ((k i : ℝ) : ℂ) * (α i : ℂ))) +
              (2 * (Real.pi : ℂ) * Complex.I * (∑ i : Fin d, ((k i : ℝ) : ℂ) * z i)) := by
          simp_rw [mul_add, Finset.sum_add_distrib]
          ring
        rw [hexp_add, Complex.exp_add]
        calc
          homologicalTrigCoeff α vHat k *
                (Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                    ∑ i : Fin d, ((k i : ℝ) : ℂ) * (α i : ℂ)) *
                  Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                    ∑ i : Fin d, ((k i : ℝ) : ℂ) * z i)) -
              homologicalTrigCoeff α vHat k *
                Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                  ∑ i : Fin d, ((k i : ℝ) : ℂ) * z i)
            = (homologicalTrigCoeff α vHat k * trigSmallDivisor α k) *
                Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                  ∑ i : Fin d, ((k i : ℝ) : ℂ) * z i) := by
                unfold trigSmallDivisor
                ring
          _ = vHat k *
                Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                  ∑ i : Fin d, ((k i : ℝ) : ℂ) * z i) := by
                rw [hcore.2.2.2.2 vHat]
      · -- Complex analytic strip supremum bound
        intro hδσ z hz
        have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hD.1
        unfold fourierTrigPoly
        calc
          ‖∑ k ∈ F, homologicalTrigCoeff α vHat k *
              Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                ∑ i : Fin d, ((k i : ℝ) : ℂ) * z i)‖
            ≤ ∑ k ∈ F, ‖homologicalTrigCoeff α vHat k *
                Complex.exp (2 * (Real.pi : ℂ) * Complex.I *
                  ∑ i : Fin d, ((k i : ℝ) : ℂ) * z i)‖ := norm_sum_le F _
          _ ≤ ∑ k ∈ F,
                ‖homologicalTrigCoeff α vHat k‖ *
                  Real.exp ((σ - δ) * (intSupNorm k : ℝ)) := by
              refine Finset.sum_le_sum ?_
              intro k _
              rw [norm_mul, Complex.norm_exp]
              gcongr
              have hre :
                  (2 * (Real.pi : ℂ) * Complex.I *
                    ∑ i : Fin d, ((k i : ℝ) : ℂ) * z i).re =
                    -(2 * Real.pi * ∑ i : Fin d, (k i : ℝ) * (z i).im) := by
                have h1 :
                    2 * (Real.pi : ℂ) * Complex.I * ∑ i : Fin d, ((k i : ℝ) : ℂ) * z i =
                      (((2 * Real.pi : ℝ) : ℂ) * (∑ i : Fin d, ((k i : ℝ) : ℂ) * z i)) *
                        Complex.I := by push_cast; ring
                rw [h1, Complex.mul_I_re]
                simp [Complex.mul_im]
              rw [hre]
              have hsum_im :
                  -(∑ i : Fin d, (k i : ℝ) * (z i).im) ≤
                    (d : ℝ) * (intSupNorm k : ℝ) *
                      ((σ - δ) / (2 * Real.pi * (d : ℝ))) := by
                have h1 :
                    -(∑ i : Fin d, (k i : ℝ) * (z i).im) ≤
                      ∑ i : Fin d, |(k i : ℝ) * (z i).im| := by
                  calc
                    -(∑ i : Fin d, (k i : ℝ) * (z i).im)
                      ≤ |∑ i : Fin d, (k i : ℝ) * (z i).im| := neg_le_abs _
                    _ ≤ ∑ i : Fin d, |(k i : ℝ) * (z i).im| := Finset.abs_sum_le_sum_abs _ _
                have h2 :
                    ∑ i : Fin d, |(k i : ℝ) * (z i).im| ≤
                      ∑ _i : Fin d,
                        (intSupNorm k : ℝ) * ((σ - δ) / (2 * Real.pi * (d : ℝ))) := by
                  refine Finset.sum_le_sum ?_
                  intro i _
                  rw [abs_mul]
                  have hki : |(k i : ℝ)| ≤ (intSupNorm k : ℝ) := by
                    have hnat : (k i).natAbs ≤ intSupNorm k :=
                      Finset.le_sup (f := fun j => (k j).natAbs) (Finset.mem_univ i)
                    have hcast : (((k i).natAbs : ℕ) : ℝ) ≤ (intSupNorm k : ℝ) :=
                      Nat.cast_le.mpr hnat
                    simpa [Int.cast_abs] using hcast
                  have hzi : |(z i).im| ≤ (σ - δ) / (2 * Real.pi * (d : ℝ)) := hz i
                  exact mul_le_mul hki hzi (abs_nonneg _) (Nat.cast_nonneg _)
                have h3 :
                    (∑ _i : Fin d,
                        (intSupNorm k : ℝ) * ((σ - δ) / (2 * Real.pi * (d : ℝ)))) =
                      (d : ℝ) * (intSupNorm k : ℝ) *
                        ((σ - δ) / (2 * Real.pi * (d : ℝ))) := by
                  simp [Finset.sum_const, mul_assoc]
                exact le_trans h1 (h3 ▸ h2)
              have hmul_pi :
                  -(2 * Real.pi * ∑ i : Fin d, (k i : ℝ) * (z i).im) ≤
                    (2 * Real.pi) *
                      ((d : ℝ) * (intSupNorm k : ℝ) *
                        ((σ - δ) / (2 * Real.pi * (d : ℝ)))) := by
                have : -(2 * Real.pi * ∑ i : Fin d, (k i : ℝ) * (z i).im) =
                    (2 * Real.pi) * (-(∑ i : Fin d, (k i : ℝ) * (z i).im)) := by ring
                rw [this]
                exact mul_le_mul_of_nonneg_left hsum_im (by positivity)
              have hsimpl :
                  (2 * Real.pi) *
                    ((d : ℝ) * (intSupNorm k : ℝ) *
                      ((σ - δ) / (2 * Real.pi * (d : ℝ)))) =
                    (σ - δ) * (intSupNorm k : ℝ) := by
                field_simp [Real.pi_ne_zero, hd_pos.ne']
              exact hsimpl ▸ hmul_pi
          _ ≤ (4 * γ)⁻¹ * ((τ / (Real.exp 1 * δ)) ^ τ) *
                ∑ k ∈ F, ‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ)) := hsum_bound
      · -- High-mode UV remainder bound (N ≤ intSupNorm k)
        have hδ2 : 0 < δ / 2 := half_pos hδ
        have hfilter :
            ∑ k ∈ F.filter (fun k => N ≤ intSupNorm k),
                ‖homologicalTrigCoeff α vHat k‖ * Real.exp ((σ - δ) * (intSupNorm k : ℝ)) ≤
              ∑ k ∈ F.filter (fun k => N ≤ intSupNorm k),
                (4 * γ)⁻¹ * ((2 * τ / (Real.exp 1 * δ)) ^ τ) *
                  Real.exp (-(δ / 2) * (N : ℝ)) *
                  (‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ))) := by
          refine Finset.sum_le_sum ?_
          intro k hk_filt
          rcases Finset.mem_filter.mp hk_filt with ⟨hkF, hNk⟩
          have hk_ne : k ≠ 0 := by intro h0; subst h0; exact h0F hkF
          have hstep2 := mode_term_bound hD vHat hk_ne σ (δ / 2) hδ2
          have hN_real : (N : ℝ) ≤ (intSupNorm k : ℝ) := Nat.cast_le.mpr hNk
          have hexp_N :
              Real.exp (-(δ / 2) * (intSupNorm k : ℝ)) ≤ Real.exp (-(δ / 2) * (N : ℝ)) := by
            apply Real.exp_le_exp.mpr
            nlinarith
          have hexp_decomp :
              Real.exp ((σ - δ) * (intSupNorm k : ℝ)) =
                Real.exp ((σ - δ / 2) * (intSupNorm k : ℝ)) *
                  Real.exp (-(δ / 2) * (intSupNorm k : ℝ)) := by
            rw [← Real.exp_add]; congr 1; ring
          have hratio : τ / (Real.exp 1 * (δ / 2)) = 2 * τ / (Real.exp 1 * δ) := by
            field_simp [(Real.exp_pos 1).ne', hδ.ne']
          rw [hexp_decomp, ← mul_assoc]
          calc
            (‖homologicalTrigCoeff α vHat k‖ *
                Real.exp ((σ - δ / 2) * (intSupNorm k : ℝ))) *
                Real.exp (-(δ / 2) * (intSupNorm k : ℝ))
              ≤ ((4 * γ)⁻¹ * ((τ / (Real.exp 1 * (δ / 2))) ^ τ) *
                  (‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ)))) *
                  Real.exp (-(δ / 2) * (N : ℝ)) := by
                  exact mul_le_mul hstep2 hexp_N (Real.exp_pos _).le (by
                    have := hD.2.1; have := hD.2.2.1; positivity)
            _ = (4 * γ)⁻¹ * ((2 * τ / (Real.exp 1 * δ)) ^ τ) *
                  Real.exp (-(δ / 2) * (N : ℝ)) *
                  (‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ))) := by
                  rw [hratio]; ring
        have hsub :
            ∑ k ∈ F.filter (fun k => N ≤ intSupNorm k),
                (4 * γ)⁻¹ * ((2 * τ / (Real.exp 1 * δ)) ^ τ) *
                  Real.exp (-(δ / 2) * (N : ℝ)) *
                  (‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ))) ≤
              ∑ k ∈ F,
                (4 * γ)⁻¹ * ((2 * τ / (Real.exp 1 * δ)) ^ τ) *
                  Real.exp (-(δ / 2) * (N : ℝ)) *
                  (‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ))) := by
          refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ F) ?_
          intro k _ _
          have := hD.2.1; have := hD.2.2.1
          positivity
        have hsub_mul :
            (4 * γ)⁻¹ * ((2 * τ / (Real.exp 1 * δ)) ^ τ) * Real.exp (-(δ / 2) * (N : ℝ)) *
                ∑ k ∈ F.filter (fun k => N ≤ intSupNorm k),
                  ‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ)) ≤
              (4 * γ)⁻¹ * ((2 * τ / (Real.exp 1 * δ)) ^ τ) * Real.exp (-(δ / 2) * (N : ℝ)) *
                ∑ k ∈ F, ‖vHat k‖ * Real.exp (σ * (intSupNorm k : ℝ)) := by
          simpa only [← Finset.mul_sum] using hsub
        rw [← Finset.mul_sum] at hfilter
        exact le_trans hfilter hsub_mul
    · -- Infinite Summable / tsum Cauchy–Fourier bound
      intro vHat kSeq σ δ hkSeq hδ hSum
      let C : ℝ := (4 * γ)⁻¹ * ((τ / (Real.exp 1 * δ)) ^ τ)
      have hdom : Summable (fun m : ℕ =>
          C * (‖vHat (kSeq m)‖ * Real.exp (σ * (intSupNorm (kSeq m) : ℝ)))) :=
        hSum.mul_left C
      have hterm_le : ∀ m : ℕ,
          ‖homologicalTrigCoeff α vHat (kSeq m)‖ *
              Real.exp ((σ - δ) * (intSupNorm (kSeq m) : ℝ)) ≤
            C * (‖vHat (kSeq m)‖ * Real.exp (σ * (intSupNorm (kSeq m) : ℝ))) :=
        fun m => mode_term_bound hD vHat (hkSeq m) σ δ hδ
      have hSum_u : Summable (fun m : ℕ =>
          ‖homologicalTrigCoeff α vHat (kSeq m)‖ *
            Real.exp ((σ - δ) * (intSupNorm (kSeq m) : ℝ))) :=
        Summable.of_nonneg_of_le (fun _ => by positivity) hterm_le hdom
      refine ⟨hSum_u, ?_⟩
      calc
        (∑' m : ℕ, ‖homologicalTrigCoeff α vHat (kSeq m)‖ *
            Real.exp ((σ - δ) * (intSupNorm (kSeq m) : ℝ)))
          ≤ ∑' m : ℕ, C * (‖vHat (kSeq m)‖ *
              Real.exp (σ * (intSupNorm (kSeq m) : ℝ))) :=
            hSum_u.tsum_le_tsum hterm_le hdom
        _ = C * ∑' m : ℕ, ‖vHat (kSeq m)‖ *
              Real.exp (σ * (intSupNorm (kSeq m) : ℝ)) := tsum_mul_left
  · -- Part 3: Explicit irrational algebraic witness α = (√2)
    refine ⟨irrational_sqrt_two, ?_⟩
    intro n
    have hτ_pos : (0 : ℝ) < 1 + 1 / ((n : ℝ) + 1) := by positivity
    refine ⟨le_refl 1, by norm_num, hτ_pos, ?_⟩
    intro k₀ k hk_ne
    let k₁ : ℤ := k 0
    have hk₁_ne : k₁ ≠ 0 := by
      intro h0
      apply hk_ne
      ext i
      fin_cases i
      exact h0
    have hsup_eq : intSupNorm k = k₁.natAbs := by
      simp [intSupNorm, k₁]
    have hres_eq : inhomResonance (fun _ => Real.sqrt 2) k₀ k =
        (k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2 := by
      simp [inhomResonance, k₁]
    have hk₁_abs_ge1 : (1 : ℝ) ≤ |(k₁ : ℝ)| := by
      have h1 : 1 ≤ k₁.natAbs := Nat.one_le_iff_ne_zero.mpr (Int.natAbs_ne_zero.mpr hk₁_ne)
      have h2 : ((1 : ℕ) : ℝ) ≤ ((k₁.natAbs : ℕ) : ℝ) := Nat.cast_le.mpr h1
      simpa [Int.cast_abs] using h2
    have hsup_real : (intSupNorm k : ℝ) = |(k₁ : ℝ)| := by
      rw [hsup_eq]
      simp [Int.cast_abs]
    have hnorm_int_ne : k₀ ^ 2 - 2 * k₁ ^ 2 ≠ 0 := by
      intro hzero
      have hsq : ((k₀ : ℝ) / (k₁ : ℝ)) ^ 2 = (Real.sqrt 2) ^ 2 := by
        rw [Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
        have hk₁_r : (k₁ : ℝ) ≠ 0 := Int.cast_ne_zero.mpr hk₁_ne
        have hcast : (k₀ : ℝ) ^ 2 - 2 * (k₁ : ℝ) ^ 2 = 0 := by exact_mod_cast hzero
        field_simp [hk₁_r]
        linarith
      rcases sq_eq_sq_iff_eq_or_eq_neg.mp hsq with hpos | hneg
      · exact irrational_sqrt_two ⟨(k₀ : ℚ) / (k₁ : ℚ), by push_cast; exact hpos⟩
      · exact irrational_sqrt_two ⟨(-(k₀ : ℚ)) / (k₁ : ℚ), by
          push_cast
          rw [neg_div, hneg, neg_neg]⟩
    have hnorm_ge1 : (1 : ℝ) ≤ |(k₀ : ℝ) ^ 2 - 2 * (k₁ : ℝ) ^ 2| := by
      have h1 : 1 ≤ (k₀ ^ 2 - 2 * k₁ ^ 2).natAbs :=
        Nat.one_le_iff_ne_zero.mpr (Int.natAbs_ne_zero.mpr hnorm_int_ne)
      have h2 : ((1 : ℕ) : ℝ) ≤ (((k₀ ^ 2 - 2 * k₁ ^ 2).natAbs : ℕ) : ℝ) :=
        Nat.cast_le.mpr h1
      have h3 : (((k₀ ^ 2 - 2 * k₁ ^ 2).natAbs : ℕ) : ℝ) =
          |((k₀ ^ 2 - 2 * k₁ ^ 2 : ℤ) : ℝ)| := by simp [Int.cast_abs]
      rw [h3] at h2
      push_cast at h2
      exact h2
    have hprod_id :
        |(k₀ : ℝ) ^ 2 - 2 * (k₁ : ℝ) ^ 2| =
          |(k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2| * |(k₀ : ℝ) - (k₁ : ℝ) * Real.sqrt 2| := by
      rw [← abs_mul]
      congr 1
      have h2 : (Real.sqrt 2) ^ 2 = 2 := Real.sq_sqrt (by norm_num)
      calc
        (k₀ : ℝ) ^ 2 - 2 * (k₁ : ℝ) ^ 2
          = (k₀ : ℝ) ^ 2 - (Real.sqrt 2) ^ 2 * (k₁ : ℝ) ^ 2 := by rw [h2]
        _ = ((k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2) * ((k₀ : ℝ) - (k₁ : ℝ) * Real.sqrt 2) := by
            ring
    have hsqrt2_lt : Real.sqrt 2 < 3 / 2 := by
      rw [Real.sqrt_lt' (by norm_num)]
      norm_num
    have hliouville :
        (1 / 4 : ℝ) * |(k₁ : ℝ)|⁻¹ ≤ |(k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2| := by
      by_cases hhalf : (1 / 2 : ℝ) ≤ |(k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2|
      · have hinv_le1 : |(k₁ : ℝ)|⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hk₁_abs_ge1
        linarith
      · push_neg at hhalf
        have hconj : |(k₀ : ℝ) - (k₁ : ℝ) * Real.sqrt 2| < 4 * |(k₁ : ℝ)| := by
          have hdecomp :
              (k₀ : ℝ) - (k₁ : ℝ) * Real.sqrt 2 =
                ((k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2) - 2 * ((k₁ : ℝ) * Real.sqrt 2) := by ring
          have htri :
              |(k₀ : ℝ) - (k₁ : ℝ) * Real.sqrt 2| ≤
                |(k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2| + |2 * ((k₁ : ℝ) * Real.sqrt 2)| := by
            rw [hdecomp]; exact abs_sub _ _
          have habs2 : |2 * ((k₁ : ℝ) * Real.sqrt 2)| = 2 * |(k₁ : ℝ)| * Real.sqrt 2 := by
            rw [abs_mul, abs_mul, abs_of_nonneg (by norm_num : (0 : ℝ) ≤ 2),
              abs_of_nonneg (Real.sqrt_nonneg 2)]
            ring
          nlinarith
        have h1_lt : (1 : ℝ) ≤ |(k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2| * (4 * |(k₁ : ℝ)|) := by
          calc
            (1 : ℝ) ≤ |(k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2| *
                |(k₀ : ℝ) - (k₁ : ℝ) * Real.sqrt 2| := hprod_id ▸ hnorm_ge1
            _ ≤ |(k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2| * (4 * |(k₁ : ℝ)|) :=
                mul_le_mul_of_nonneg_left hconj.le (abs_nonneg _)
        have hk1_pos : (0 : ℝ) < 4 * |(k₁ : ℝ)| := by linarith
        have hdiv := (div_le_iff₀ hk1_pos).mpr h1_lt
        have heq : (1 : ℝ) / (4 * |(k₁ : ℝ)|) = (1 / 4 : ℝ) * |(k₁ : ℝ)|⁻¹ := by ring
        exact heq ▸ hdiv
    have hrpow_le :
        (intSupNorm k : ℝ) ^ (-(1 + 1 / ((n : ℝ) + 1))) ≤ |(k₁ : ℝ)|⁻¹ := by
      rw [hsup_real, ← Real.rpow_neg_one]
      refine Real.rpow_le_rpow_of_exponent_le hk₁_abs_ge1 ?_
      have : (0 : ℝ) ≤ 1 / ((n : ℝ) + 1) := by positivity
      linarith
    rw [hres_eq]
    calc
      (1 / 4 : ℝ) * ((intSupNorm k : ℝ) ^ (-(1 + 1 / ((n : ℝ) + 1))))
        ≤ (1 / 4 : ℝ) * |(k₁ : ℝ)|⁻¹ := by gcongr
      _ ≤ |(k₀ : ℝ) + (k₁ : ℝ) * Real.sqrt 2| := hliouville


end ResearchProofs.Projects.AlpogeCorollaries

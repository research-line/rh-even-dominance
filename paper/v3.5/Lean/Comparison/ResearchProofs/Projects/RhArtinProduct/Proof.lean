import Mathlib.Analysis.SpecialFunctions.Complex.LogBounds
import Mathlib.Analysis.Complex.LocallyUniformLimit
import Mathlib.LinearAlgebra.Eigenspace.Semisimple
import Mathlib.Algebra.DirectSum.Module
import Mathlib.FieldTheory.IsAlgClosed.Basic
import Mathlib.FieldTheory.Separable
import Mathlib.LinearAlgebra.Charpoly.ToMatrix
import ResearchProofs.Projects.RhArtinProduct.Spec
/- The local determinant interface comes from the December statement. The
   trace average and exponential series are motivated by the November
   archive, Artin/MemInvariantsCompSubtypeIff and Artin/Series.
   The comparison and analytic product proof are independent of that build. -/

namespace ArtinProduct
noncomputable section
open NumberField IsDedekindDomain
open ArtinHolomorphy ArtinHolomorphy.ArtinLSeries
open scoped BigOperators

variable {K L : Type} [Field K] [NumberField K] [Field L] [NumberField L] [Algebra K L]
  {V : Type} [AddCommGroup V] [Module ℂ V] [FiniteDimensional ℂ V]
  {ρ : Representation ℂ (L ≃ₐ[K] L) V} {v : HeightOneSpectrum (𝓞 K)}

omit [NumberField K] [NumberField L] [FiniteDimensional ℂ V] in
lemma lift_power (d : Datum ρ v) (m : ℕ) (x : inertiaInvariants ρ d.Q) :
    ((d.A ^ m) x : V) = ρ (d.σ ^ m) x := by
  induction m with
  | zero => simp
  | succ m ih =>
    rw [pow_succ', Module.End.mul_apply, d.onFix, ih, pow_succ', map_mul,
      Module.End.mul_apply]

lemma avg_eq (d : Datum ρ v) (m : ℕ) :
    avg d m = LinearMap.trace ℂ _ (d.A ^ m) := by
  classical
  let I := d.Q.inertia (L ≃ₐ[K] L)
  let _ : Fintype I := Fintype.ofFinite I
  let _ : Invertible (Fintype.card I : ℂ) :=
    invertibleOfNonzero (Nat.cast_ne_zero.mpr Fintype.card_pos.ne')
  let τ : Representation ℂ I V := ρ.comp I.subtype
  let W := inertiaInvariants ρ d.Q
  let π := τ.averageMap.codRestrict W τ.averageMap_invariant
  let B := ρ (d.σ ^ m)
  have he : d.A ^ m = π ∘ₗ B ∘ₗ W.subtype := by
    apply LinearMap.ext
    intro x
    apply Subtype.ext
    change ((d.A ^ m) x : V) = τ.averageMap (ρ (d.σ ^ m) x)
    rw [← lift_power d m x]
    exact (τ.averageMap_id _ ((d.A ^ m) x).property).symm
  have he' : (B ∘ₗ W.subtype) ∘ₗ π = B * τ.averageMap := rfl
  rw [he, LinearMap.trace_comp_comm', he']
  change (Nat.card I : ℂ)⁻¹ * ∑ᶠ i : I, LinearMap.trace ℂ V (ρ (d.σ ^ m * i.val)) = _
  rw [finsum_eq_sum_of_fintype, Nat.card_eq_fintype_card]
  simp [Representation.averageMap, GroupAlgebra.average, B, τ, Finset.mul_sum,
    _root_.map_sum, invOf_eq_inv, Algebra.mul_smul_comm, map_mul]

omit [NumberField K] [NumberField L] [FiniteDimensional ℂ V] in
lemma finite_power (d : Datum ρ v) [Finite (L ≃ₐ[K] L)] :
    d.A ^ Nat.card (L ≃ₐ[K] L) = 1 := by
  apply LinearMap.ext
  intro x
  apply Subtype.ext
  rw [lift_power, pow_card_eq_one', map_one]
  rfl

open Polynomial in
lemma det_rev (A : Module.End ℂ V) (z : ℂ) :
    A.charpoly.reverse.eval z = LinearMap.det (1 - z • A) := by
  classical
  let b := Module.finBasis ℂ V
  rw [← LinearMap.charpoly_toMatrix A b, Matrix.reverse_charpoly, Matrix.charpolyRev,
    ← coe_evalRingHom, RingHom.map_det, ← LinearMap.det_toMatrix b, map_sub,
    map_sub, LinearMap.toMatrix_one, map_one, map_smul (LinearMap.toMatrix b b)]
  congr 2
  ext i j
  simp [RingHom.mapMatrix_apply, Matrix.map_apply]
  exact mul_comm _ _

omit [FiniteDimensional ℂ V] in
lemma family_data (ρ : Representation ℂ (L ≃ₐ[K] L) V) [IsGalois K L] :
    Nonempty (∀ v, Datum ρ v) := by
  suffices h : ∀ v, Nonempty (Datum ρ v) from ⟨fun v => Classical.choice (h v)⟩
  intro w
  obtain ⟨_, Q, hp, hv, σ, hs, A, ha, _⟩ := local_exists ρ w
  exact ⟨Q, hp, hv, σ, hs, A, ha⟩

omit [NumberField K] [NumberField L] [FiniteDimensional ℂ V] in
lemma datum_factor (d : Datum ρ v) :
    IsEulerFactor ρ v (fun z => LinearMap.det (1 - z • d.A)) :=
  ⟨d.Q, d.prime, d.overEq, d.σ, d.frob, d.A, d.onFix, fun _ => rfl⟩

lemma factor_eq [IsGalois K L] (d : Datum ρ v) (P : ℂ → ℂ) :
    IsEulerFactor ρ v P ↔ ∀ z, P z = d.A.charpoly.reverse.eval z := by
  simp_rw [det_rev]
  constructor
  · intro h z
    exact congrFun (local_unique ρ v h (datum_factor d)) z
  · intro h
    exact (funext h).symm ▸ datum_factor d

section Spectrum
open Polynomial Module DirectSum

lemma periodic_spectrum (A : End ℂ V) {n : ℕ} (hn : 0 < n) (ha : A ^ n = 1) :
    ∃ (ι : Type) (_ : Fintype ι) (u : ι → ℂ),
      (∀ i, ‖u i‖ = 1) ∧ (∀ m : ℕ, LinearMap.trace ℂ V (A ^ m) = ∑ i, u i ^ m) ∧
      (∀ z : ℂ, LinearMap.det (1 - z • A) = ∏ i, (1 - z * u i)) := by
  classical
  have hp := Polynomial.separable_X_pow_sub_C (1 : ℂ) (Nat.cast_ne_zero.mpr hn.ne') one_ne_zero
  have hA : A.IsSemisimple :=
    End.isSemisimple_of_squarefree_aeval_eq_zero hp.squarefree (by simp [ha])
  have hi : IsInternal A.eigenspace :=
    (isInternal_submodule_iff_iSupIndep_and_iSup_eq_top _).mpr
      ⟨A.eigenspaces_iSupIndep, hA.iSup_eigenspace_eq_top⟩
  let β := fun a => Basis.ofVectorSpace ℂ (A.eigenspace a)
  let ι := (a : ℂ) × ↥(Basis.ofVectorSpaceIndex ℂ (A.eigenspace a))
  let b : Basis ι ℂ V := hi.collectedBasis β
  let _ : Fintype ι := FiniteDimensional.fintypeBasisIndex b
  let u : ι → ℂ := fun i => i.1
  have hb (i : ι) : A (b i) = u i • b i := by
    refine End.mem_eigenspace_iff.mp ?_
    unfold b
    rw [hi.collectedBasis_coe]
    exact (β i.1 i.2).property
  have hd : LinearMap.toMatrix b b A = Matrix.diagonal u := by
    ext i j
    rw [LinearMap.toMatrix_apply, hb, map_smul, b.repr_self, Matrix.diagonal_apply]
    by_cases h : i = j
    · subst j
      simp
    · simp [h]
  refine ⟨ι, inferInstance, u, ?_, ?_, ?_⟩
  · intro i
    have hu : u i ^ n = 1 := by
      have hh := congrArg (LinearMap.toMatrix b b) ha
      rw [← LinearMap.toMatrix_pow, hd, Matrix.diagonal_pow, LinearMap.toMatrix_one] at hh
      simpa using congrArg (fun M => M i i) hh
    have hnp : ‖u i‖ ^ n = (1:ℝ) ^ n := by rw [← norm_pow, hu, norm_one, one_pow]
    exact le_antisymm
      (le_of_not_gt fun h => (pow_lt_pow_left₀ h zero_le_one hn.ne').ne hnp.symm)
      (le_of_not_gt fun h => (pow_lt_pow_left₀ h (norm_nonneg _) hn.ne').ne hnp)
  · intro m
    rw [LinearMap.trace_eq_matrix_trace _ b, ← LinearMap.toMatrix_pow, hd, Matrix.diagonal_pow,
      Matrix.trace_diagonal]
    rfl
  · intro z
    rw [← LinearMap.det_toMatrix b, map_sub, LinearMap.toMatrix_one, map_smul, hd,
      ← Matrix.diagonal_one, ← Matrix.diagonal_smul, Matrix.diagonal_sub,
      Matrix.det_diagonal]
    rfl

end Spectrum

lemma exp_trace (A : Module.End ℂ V) {n : ℕ} (hn : 0 < n) (ha : A ^ n = 1)
    {z : ℂ} (hz : ‖z‖ < 1) :
    Complex.exp (∑' m : ℕ, LinearMap.trace ℂ V (A ^ m) * z ^ m / (m : ℂ)) =
    (LinearMap.det (1 - z • A))⁻¹ := by
  classical
  obtain ⟨ι, _, u, hu, ht, hd⟩ := periodic_spectrum A hn ha
  have hb (i : ι) : ‖u i * z‖ < 1 := by rwa [norm_mul, hu, one_mul]
  have hr (i : ι) : 1 - u i * z ≠ 0 := by
    intro h
    have := hb i
    rw [← sub_eq_zero.mp h, norm_one] at this
    exact (lt_irrefl _ this)
  have he (m : ℕ) : LinearMap.trace ℂ V (A ^ m) * z ^ m / (m : ℂ) =
      ∑ i, (u i * z) ^ m / (m : ℂ) := by
    simp only [ht, Finset.sum_mul, Finset.sum_div, mul_pow]
  have hh : HasSum (fun m : ℕ => ∑ i, (u i * z) ^ m / (m : ℂ))
      (∑ i, -Complex.log (1 - u i * z)) :=
    hasSum_sum (f := fun i (m : ℕ) => (u i * z) ^ m / (m : ℂ))
      fun i _ => Complex.hasSum_taylorSeries_neg_log (hb i)
  simp_rw [he]
  rw [hh.tsum_eq, Complex.exp_sum, hd, ← Finset.prod_inv_distrib]
  exact Finset.prod_congr rfl fun i _ => by rw [Complex.exp_neg, Complex.exp_log (hr i), mul_comm]

lemma avg_uniform (d : Datum ρ v) (m : ℕ) :
    ‖avg d m‖ ≤ (Module.finrank ℂ V : ℝ) := by
  classical
  obtain ⟨ι, _, u, hu, ht, _⟩ :=
    periodic_spectrum d.A Nat.card_pos (finite_power d)
  let W := inertiaInvariants ρ d.Q
  have hc : Fintype.card ι = Module.finrank ℂ W := by
    have h := ht 0
    simp [LinearMap.trace_one] at h
    exact h.symm
  rw [avg_eq, ht]
  refine (norm_sum_le _ _).trans ?_
  simp only [norm_pow, hu, one_pow, Finset.sum_const, nsmul_eq_mul, Finset.card_univ, mul_one, hc]
  exact_mod_cast W.finrank_le

section NormSum
open Ideal Filter nonZeroDivisors

/-- Count by norm, including the zero ideal only on the two sides of the
    intermediate count. Compare Mathlib.NumberTheory.NumberField.DedekindZeta,
    proof of tendsto_sub_one_mul_dedekindZeta_nhdsGT (X. Roblot, Apache 2.0). -/
lemma sum_ideals (K : Type) [Field K] [NumberField K] {a : ℝ} (ha : 1 < a) :
    Summable fun I : Ideal (𝓞 K) => (absNorm I : ℝ) ^ (-a) := by
  let c (n : ℕ) : ℝ := Nat.card {I : Ideal (𝓞 K) // absNorm I = n}
  have hc : ∀ n, 0 ≤ c n := fun n => Nat.cast_nonneg _
  have hcnt (n : ℕ) :
      ∑ k ∈ Finset.Icc 1 n, c k =
        (Nat.card {I : (Ideal (𝓞 K))⁰ // absNorm (I : Ideal (𝓞 K)) ≤ n} : ℝ) := by
    unfold c
    rw [← Nat.cast_sum]
    congr 1
    rw [← add_left_inj 1, ← card_norm_le_eq_card_norm_le_add_one,
      show Finset.Icc 1 n = Finset.Ioc 0 n from Finset.Icc_succ_left_eq_Ioc _ _,
      show 1 = Nat.card {I : Ideal (𝓞 K) // absNorm I = 0} by simp [Ideal.absNorm_eq_zero_iff],
      Finset.sum_Ioc_add_eq_sum_Icc n.zero_le, ← Finset.card_preimage_eq_sum_card_image_eq
        (fun k _ => Ideal.finite_setOfPred_absNorm_eq k)]
    simp [Set.coe_eq_subtype]
  have hsum : LSeriesSummable (fun n => (c n : ℂ)) a := by
    refine LSeriesSummable_of_sum_norm_bigO_and_nonneg ?_ hc zero_le_one (by simpa using ha)
    simp only [Real.rpow_one, hcnt]
    refine Asymptotics.isBigO_of_div_tendsto_nhds ?_ _
      (((NumberField.Ideal.tendsto_norm_le_div_atTop₀ K).comp
        tendsto_natCast_atTop_atTop).congr ?_)
    · filter_upwards [eventually_gt_atTop 0] with n hn
      intro he
      exact False.elim ((Nat.cast_ne_zero.mpr hn.ne') he)
    · intro n
      simp only [Function.comp_apply, Nat.cast_le, Pi.div_apply]
  let S (n : ℕ) : Set (Ideal (𝓞 K)) := {I | absNorm I = n}
  rw [summable_partition (s := S) (fun I => Real.rpow_nonneg (Nat.cast_nonneg _) _)
    (fun I => ⟨absNorm I, rfl, fun _ h => Eq.symm h⟩)]
  refine ⟨fun n => ?_, ?_⟩
  · have : Finite (S n) := (Ideal.finite_setOfPred_absNorm_eq n).to_subtype
    exact Summable.of_finite
  · unfold LSeriesSummable at hsum
    refine hsum.norm.congr fun n => ?_
    have he (I : S n) : absNorm (I : Ideal (𝓞 K)) = n := I.property
    simp_rw [he, tsum_const, nsmul_eq_mul, LSeries.norm_term_eq]
    by_cases h : n = 0
    · simp [h, Real.zero_rpow (by linarith : -a ≠ 0)]
    · rw [ite_eq_right h, Real.rpow_neg (Nat.cast_nonneg n) a, Complex.ofReal_re, div_eq_mul_inv]
      congr 1
      rw [Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (hc n)]
      rfl

lemma place_sum (K : Type) [Field K] [NumberField K] {a : ℝ} (ha : 1 < a) :
    Summable fun v : HeightOneSpectrum (𝓞 K) => (absNorm v.asIdeal : ℝ) ^ (-a) :=
  (sum_ideals K ha).comp_injective (i := HeightOneSpectrum.asIdeal)
    (fun _ _ h => HeightOneSpectrum.ext h)

lemma norm_ge (v : HeightOneSpectrum (𝓞 K)) : 2 ≤ absNorm v.asIdeal := by
  have hn := mt absNorm_eq_zero_iff.mp v.ne_bot
  have ht := mt absNorm_eq_one_iff.mp v.isPrime.ne_top
  omega

end NormSum

section Bounds

/-- A vertical majorant, uniform in the simultaneous choices. -/
def bound (r a : ℝ) (p : HeightOneSpectrum (𝓞 K) × ℕ) : ℝ :=
  (2 * r * (Ideal.absNorm p.1.asIdeal : ℝ) ^ (-a)) * (1 / 2) ^ p.2

lemma summable_bound (K : Type) [Field K] [NumberField K] {r a : ℝ} (hr : 0 ≤ r) (ha : 1 < a) :
    Summable (bound (K := K) r a) := by
  let f (w : HeightOneSpectrum (𝓞 K)) : ℝ := 2 * r * (Ideal.absNorm w.asIdeal : ℝ) ^ (-a)
  have he : Summable f := (place_sum K ha).mul_left (2 * r)
  have hp : 0 ≤ f := fun w => by dsimp [f]; positivity
  exact he.mul_of_nonneg summable_geometric_two hp (fun _ => by positivity)

lemma prime_weight (v : HeightOneSpectrum (𝓞 K)) {s : ℂ} {a : ℝ}
    (ha : 1 ≤ a) (hs : a ≤ s.re) :
    ‖(Ideal.absNorm v.asIdeal : ℂ) ^ (-s)‖ ≤ (Ideal.absNorm v.asIdeal : ℝ) ^ (-a) ∧
    (Ideal.absNorm v.asIdeal : ℝ) ^ (-a) ≤ 1 / 2 := by
  have hp := norm_ge v
  have he : (2 : ℝ) ≤ Ideal.absNorm v.asIdeal := by exact_mod_cast hp
  have h1 : (1 : ℝ) ≤ Ideal.absNorm v.asIdeal := le_trans (by norm_num) he
  rw [Complex.norm_natCast_cpow_of_pos (by omega), Complex.neg_re]
  refine ⟨Real.rpow_le_rpow_of_exponent_le h1 (neg_le_neg hs), ?_⟩
  apply (Real.rpow_le_rpow_of_exponent_le h1 (neg_le_neg ha)).trans
  rw [Real.rpow_neg_one, one_div]
  exact inv_anti₀ (by norm_num) he

lemma term_bound (D : ∀ v, Datum ρ v) {a : ℝ} {s : ℂ} (ha : 1 < a) (hs : a ≤ s.re)
    (p : HeightOneSpectrum (𝓞 K) × ℕ) :
    ‖term D s p.1 p.2‖ ≤ bound (Module.finrank ℂ V) a p := by
  rcases p with ⟨w, _ | m⟩
  · simp only [term, Nat.cast_zero, div_zero, norm_zero, bound, pow_zero, mul_one]
    positivity
  · obtain ⟨h, h'⟩ := prime_weight w ha.le hs
    let z := (Ideal.absNorm w.asIdeal : ℂ) ^ (-s)
    have hz : ‖z‖ ≤ 1 / 2 := h.trans h'
    have hm : 1 ≤ ((m.succ : ℕ) : ℝ) := by exact_mod_cast Nat.succ_pos m
    change ‖avg (D w) m.succ * z ^ m.succ / (m.succ : ℂ)‖ ≤
      2 * (Module.finrank ℂ V : ℝ) * (Ideal.absNorm w.asIdeal : ℝ) ^ (-a) * (1 / 2) ^ m.succ
    rw [norm_div, norm_mul, norm_pow, Complex.norm_natCast, pow_succ' ‖z‖, pow_succ']
    apply (div_le_self (by positivity) hm).trans
    have hu := mul_le_mul h (pow_le_pow_left₀ (norm_nonneg z) hz m)
      (by positivity) (by positivity)
    apply (mul_le_mul (avg_uniform (D w) m.succ) hu (by positivity) (by positivity)).trans
    apply le_of_eq
    ring

lemma all_terms (D : ∀ v, Datum ρ v) {s : ℂ} (hs : 1 < s.re) :
    Summable (fun p : HeightOneSpectrum (𝓞 K) × ℕ => ‖term D s p.1 p.2‖) :=
  Summable.of_nonneg_of_le (fun _ => norm_nonneg _) (term_bound D hs le_rfl)
    (summable_bound K (Nat.cast_nonneg _) hs)

end Bounds

lemma holomorphic (D : ∀ v, Datum ρ v) :
    DifferentiableOn ℂ (traceL D) {s : ℂ | 1 < s.re} := by
  unfold traceL
  apply DifferentiableOn.cexp
  intro s hs
  obtain ⟨a, ha, has⟩ := exists_between (show 1 < s.re from hs)
  let U := {z : ℂ | a < z.re}
  have ho : IsOpen U := isOpen_lt continuous_const Complex.continuous_re
  let g (p : HeightOneSpectrum (𝓞 K) × ℕ) (z : ℂ) := term D z p.1 p.2
  have hg (p : HeightOneSpectrum (𝓞 K) × ℕ) : Differentiable ℂ (g p) := by
    have hne : (Ideal.absNorm p.1.asIdeal : ℂ) ≠ 0 :=
      Nat.cast_ne_zero.mpr (by have := norm_ge p.1; omega)
    exact (((differentiable_neg.const_cpow (Or.inl hne)).pow p.2).const_mul _).div_const _
  have hd : DifferentiableOn ℂ (fun z => ∑' p, g p z) U :=
    Complex.differentiableOn_tsum_of_summable_norm
      (summable_bound K (Nat.cast_nonneg (Module.finrank ℂ V)) ha)
      (fun p => (hg p).differentiableOn) ho
      (fun p _ hz => term_bound D ha (le_of_lt hz) p)
  have he : Set.EqOn (fun z => ∑' v, ∑' m, term D z v m)
      (fun z => ∑' p, g p z) U :=
    fun z hz => (all_terms D (ha.trans hz)).of_norm.tsum_prod.symm
  exact ((hd.congr he).differentiableAt (ho.mem_nhds has)).differentiableWithinAt

lemma one_factor [IsGalois K L] (D : ∀ v, Datum ρ v) {s : ℂ} (hs : 1 < s.re)
    {P : ℂ → ℂ} (hP : IsEulerFactor ρ v P) :
    (P ((Ideal.absNorm v.asIdeal : ℂ) ^ (-s)))⁻¹ = Complex.exp (∑' m, term D s v m) := by
  have hh := prime_weight v hs.le le_rfl
  have hz : ‖(Ideal.absNorm v.asIdeal : ℂ) ^ (-s)‖ < 1 :=
    (hh.1.trans hh.2).trans_lt (by norm_num)
  rw [local_unique ρ v hP (datum_factor (D v))]
  simp only [term, avg_eq]
  exact (exp_trace _ Nat.card_pos (finite_power (D v)) hz).symm

lemma product_limit [IsGalois K L] (D : ∀ v, Datum ρ v) {s : ℂ} (hs : 1 < s.re)
    {P : HeightOneSpectrum (𝓞 K) → ℂ → ℂ} (hP : ∀ v, IsEulerFactor ρ v (P v)) :
    HasProd (fun v => (P v ((Ideal.absNorm v.asIdeal : ℂ) ^ (-s)))⁻¹) (traceL D s) :=
  (all_terms D hs).of_norm.prod.hasSum.cexp.congr_fun (fun w => one_factor D hs (hP w))

lemma local_half : LocalAndHalfPlane := by
  intro K L _ _ _ _ _ _ V _ _ _ ρ
  exact ⟨family_data ρ, fun _ d => ⟨avg_eq d, factor_eq d⟩, fun D =>
    ⟨holomorphic D, fun _ hs => ⟨all_terms D hs, Complex.exp_ne_zero _,
      fun _ hP => product_limit D hs hP⟩⟩⟩

/-- Only the entire extension remains a conjectural step. -/
theorem productBridge : ProductBridge := by
  refine ⟨local_half, ArtinHolomorphy.localReduction.2.trans ?_⟩
  constructor
  · intro h K L _ _ _ _ _ _ V _ _ _ ρ hV hi hn
    obtain ⟨P, hP, f, hf, he⟩ := h K L V ρ hV hi hn
    obtain ⟨D⟩ := family_data ρ
    exact ⟨D, f, hf, fun s hs => (he s hs).unique (product_limit D hs hP)⟩
  · intro h K L _ _ _ _ _ _ V _ _ _ ρ hV hi hn
    obtain ⟨D, f, hf, he⟩ := h K L V ρ hV hi hn
    choose P hP using fun v => local_exists ρ v
    refine ⟨P, hP, f, hf, fun s hs => ?_⟩
    rw [he s hs]
    exact product_limit D hs hP

end
end ArtinProduct

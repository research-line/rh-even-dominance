import Std

/-!
Three discrete steps of Sparse sampling of Laplace transforms.
This is not a formalization of the analytic inputs, of the zero counts,
or of the Riemann hypothesis. Uses only Lean's standard library.
-/
namespace SparseSampling

/-- If q = a/D = m/k in lowest terms on the left, its denominator
divides k. The natural number m is the index of the other zeta factor. -/
theorem collision_dvd {a D m k : Nat} (ha : Nat.Coprime D a)
    (hc : a * k = m * D) : D ∣ k := by
  apply ha.dvd_of_dvd_mul_left
  rw [hc]
  exact Nat.dvd_mul_left D m

theorem divisor_coprime {D M k : Nat} (h : Nat.Coprime k M)
    (hd : D ∣ k) : Nat.Coprime D M := by
  have h1 := Nat.dvd_trans (Nat.gcd_dvd_left D M) hd
  have h2 := Nat.dvd_gcd h1 (Nat.gcd_dvd_right D M)
  rw [h.gcd_eq_one] at h2
  exact Nat.eq_one_of_dvd_one h2

/-- The modulus M is chosen divisible by all integers from 2 to B.
No nonintegral collision of denominator at most B remains. -/
theorem remove_small {a D m k M B : Nat} (ha : Nat.Coprime D a)
    (hc : a * k = m * D) (hk : Nat.Coprime k M)
    (hD : 1 < D) (hM : ∀ i, 1 < i → i ≤ B → i ∣ M) : B < D := by
  have hh := divisor_coprime hk (collision_dvd ha hc)
  apply Nat.lt_of_not_ge
  intro hh'
  have := hh.eq_one_of_dvd (hM D hD hh')
  omega

/-- For a fixed reduced ratio a/D, any two distinct colliding indices in
the chosen progression are separated by at least M*D. -/
theorem separation {a D k l m n M : Nat} (ha : Nat.Coprime D a)
    (hc : a * k = m * D) (he : a * l = n * D)
    (hk : Nat.Coprime k M) (hlt : k < l)
    (hmod : M ∣ l - k) : M * D ≤ l - k := by
  have h1 := collision_dvd ha hc
  have h2 := collision_dvd ha he
  have hcm := (divisor_coprime hk h1).symm
  have h3 := hcm.mul_dvd_of_dvd_of_dvd hmod (Nat.dvd_sub h2 h1)
  exact Nat.le_of_dvd (by omega) h3

/-- In a sorted list of r+1 colliding indices, the span is at least rMD.
Only facts at positions 0 through r are used. -/
theorem collision_count {a D M : Nat} (ha : Nat.Coprime D a)
    (k m : Nat → Nat) (r : Nat)
    (hc : ∀ i, i ≤ r → a * k i = m i * D)
    (hk : ∀ i, i < r → Nat.Coprime (k i) M)
    (hlt : ∀ i, i < r → k i < k (i+1))
    (hmod : ∀ i, i < r → M ∣ k (i+1) - k i) :
    k 0 + r * (M * D) ≤ k r := by
  induction r with
  | zero => simp
  | succ r ih =>
    have prev := ih (fun i hi => hc i (by omega))
      (fun i hi => hk i (by omega)) (fun i hi => hlt i (by omega))
      (fun i hi => hmod i (by omega))
    have step := separation ha (hc r (by omega)) (hc (r+1) (by omega))
      (hk r (by omega)) (hlt r (by omega)) (hmod r (by omega))
    have strict := hlt r (Nat.lt_succ_self r)
    rw [Nat.succ_mul]
    omega

/-- Abstract descent in the finite set of eligible zeros. The rank is
the index among distinct values of |imaginary part| / real part, in
increasing order. 'eligible' can include the required lower bound on
the real part. Analytic applications must supply the step property. -/
theorem termination {α : Type} (rank : α → Nat) (eligible pole : α → Prop)
    (step : ∀ x, eligible x → pole x ∨
      ∃ y, eligible y ∧ rank y < rank x)
    (x : α) (hx : eligible x) : ∃ y, eligible y ∧ pole y := by
  suffices ∀ n : Nat, ∀ z, eligible z → rank z < n →
      ∃ y, eligible y ∧ pole y from this (rank x + 1) x hx (by omega)
  intro n
  induction n with
  | zero =>
    intro z _ h
    omega
  | succ n ih =>
    intro z hz h
    rcases step z hz with hp | ⟨y,hy,hr⟩
    · exact ⟨z,hz,hp⟩
    · exact ih y hy (by omega)

#print axioms remove_small
#print axioms collision_count
#print axioms termination
end SparseSampling

import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

/- Compare C. Mallows, Growing Apollonian Packings, JIS 12 (2009), 09.2.1.
   A direct computation for the real Descartes reflection tree including
   the nonzero invariant of the height coordinates on the sphere.
   This independent formalization requires Mathlib only. -/
namespace SphereMoment
noncomputable section

/-- The first coordinate is the one just inserted. The next step replaces
    any one of the other three and moves it to the first position. -/
structure Q where
  a : ℝ
  b : ℝ
  c : ℝ
  d : ℝ

def S (v : Q) : ℝ := v.a + v.b + v.c + v.d
def K (v : Q) : ℝ := 2 * (v.a^2 + v.b^2 + v.c^2 + v.d^2) - S v ^ 2
def D (v : Q) : ℝ := S v ^ 2 - 12 * S v * v.a + 16 * v.a ^ 2 - 2 * K v

def left (v : Q) : Q := ⟨2 * S v - 3 * v.b, v.a, v.c, v.d⟩
def mid (v : Q) : Q := ⟨2 * S v - 3 * v.c, v.b, v.a, v.d⟩
def right (v : Q) : Q := ⟨2 * S v - 3 * v.d, v.b, v.c, v.a⟩

def P (f : Q → ℝ) (v : Q) : ℝ := (f (left v) + f (mid v) + f (right v)) / 3

def path : ℕ → Q → ℝ
  | 0 => fun v => v.a ^ 2
  | n+1 => P (path n)

/-- At the root, average the four possible previous coordinates.
    This makes each first choice equiprobable. -/
def start (f : Q → ℝ) (v : Q) : ℝ :=
  (f v + f ⟨v.b, v.a, v.c, v.d⟩ + f ⟨v.c, v.b, v.a, v.d⟩ + f ⟨v.d, v.b, v.c, v.a⟩) / 4

def moment (n : ℕ) (v : Q) : ℝ := start (path n) v

theorem invariant (v : Q) : K (left v) = K v ∧ K (mid v) = K v ∧ K (right v) = K v := by
  simp only [left, mid, right, K, S]
  constructor
  · ring
  constructor <;> ring

theorem defect (v : Q) : P D v = -(1/3) * D v := by
  simp only [P, left, mid, right, D, K, S]
  ring

set_option maxHeartbeats 1000000 in
theorem bias (n : ℕ) (v : Q) :
    3 * path (n+2) v - 20 * path (n+1) v + path n v + K v = (-(1/3))^n * D v := by
  induction n generalizing v with
  | zero =>
    simp only [path, P, left, mid, right, D, K, S, pow_zero]
    ring
  | succ n ih =>
    have a := ih (left v)
    have b := ih (mid v)
    have c := ih (right v)
    rw [(invariant v).1] at a
    rw [(invariant v).2.1] at b
    rw [(invariant v).2.2] at c
    change 3 * P (path (n+2)) v - 20 * P (path (n+1)) v + P (path n) v + K v = _
    rw [pow_succ, mul_assoc, ← defect]
    simp only [P]
    linear_combination a / 3 + b / 3 + c / 3

theorem meanK (v : Q) : start K v = K v := by
  simp only [start, K, S]
  ring

theorem cancel (v : Q) : start D v = 0 := by
  simp only [start, D, K, S]
  ring

/-- K = 0 gives the plane recurrence. K = −8 holds for the spherical
    height coordinates starting at (1,1,1,1). -/
theorem recurrence (n : ℕ) (v : Q) :
    3 * moment (n+2) v = 20 * moment (n+1) v - moment n v - K v := by
  have he : start (fun w => 3 * path (n+2) w - 20 * path (n+1) w + path n w + K w) v =
      (-(1/3))^n * start D v := by
    simp only [start, bias]
    ring
  rw [cancel, mul_zero] at he
  have hk := meanK v
  simp only [moment, start] at he hk ⊢
  linear_combination he - hk

theorem sphere (n : ℕ) :
    3 * moment (n+2) ⟨1,1,1,1⟩ =
      20 * moment (n+1) ⟨1,1,1,1⟩ - moment n ⟨1,1,1,1⟩ + 8 := by
  rw [recurrence, show K ⟨1,1,1,1⟩ = -8 by simp only [K, S]; ring, sub_neg_eq_add]

def centered (n : ℕ) (v : Q) : ℝ := moment n v - K v / 16

theorem homogeneous (n : ℕ) (v : Q) :
    3 * centered (n+2) v = 20 * centered (n+1) v - centered n v := by
  simp only [centered]
  linear_combination recurrence n v

theorem initial (v : Q) :
    moment 0 v = (S v ^ 2 + K v) / 8 ∧
    moment 1 v = (17 * S v ^ 2 + 9 * K v) / 8 := by
  simp only [moment, path, start, P, left, mid, right, K, S]
  constructor <;> ring

end
end SphereMoment
#check SphereMoment.recurrence
#check SphereMoment.sphere
#check SphereMoment.homogeneous
#check SphereMoment.initial
#print axioms SphereMoment.homogeneous
#print axioms SphereMoment.initial
#print axioms SphereMoment.recurrence
#print axioms SphereMoment.sphere

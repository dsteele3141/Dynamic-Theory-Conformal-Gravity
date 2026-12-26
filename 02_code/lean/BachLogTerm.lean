import Mathlib

/-! The algebraic step of check17, in an orthonormal Lorentzian frame. `P` is the Schouten tensor, `W` any tensor
(the Weyl tensor in the application), `BP` and `DJ` the derivative terms `□P` and `∇∇J`. -/
namespace BachLogTerm
open Finset

def e : Fin 4 → ℝ := ![-1, 1, 1, 1]
def g (a b : Fin 4) : ℝ := if a = b then e a else 0

variable (P : Fin 4 → Fin 4 → ℝ) (W : Fin 4 → Fin 4 → Fin 4 → Fin 4 → ℝ)

def J : ℝ := ∑ a, e a * P a a
def Ric (a b : Fin 4) : ℝ := 2 * P a b + J P * g a b
def Riem (a b c d : Fin 4) : ℝ :=
  W a b c d + g a c * P b d - g a d * P b c + g b d * P a c - g b c * P a d
def P2 (a b : Fin 4) : ℝ := ∑ d, e d * P a d * P b d
def nP : ℝ := ∑ a, e a * P2 P a a
/-- Curvature term of the Ricci identity. -/
def X (a b : Fin 4) : ℝ :=
  ∑ d, e d * Ric P a d * P b d - ∑ c, ∑ d, e c * e d * Riem P W d b c a * P d c
def PW (a b : Fin 4) : ℝ := ∑ c, ∑ d, e c * e d * P c d * W a c b d

/-- The Weyl part of the curvature term is `PW`. -/
theorem weyl_part (hP : ∀ a b, P a b = P b a) (h1 : ∀ a b c d, W a b c d = W b a d c)
    (h2 : ∀ a b c d, W a b c d = W c d a b) (a b : Fin 4) :
    ∑ c, ∑ d, e c * e d * W d b c a * P d c = PW P W a b := by
  unfold PW
  refine sum_congr rfl fun c _ => sum_congr rfl fun d _ => ?_
  rw [h2 d b c a, h1 a c b d, hP d c]; ring

/-- The rest is `4 P² - |P|² g`. -/
theorem schouten_part (hP : ∀ a b, P a b = P b a) (a b : Fin 4) :
    ∑ d, e d * Ric P a d * P b d
      - ∑ c, ∑ d, e c * e d * Riem P (fun _ _ _ _ => 0) d b c a * P d c
      = 4 * P2 P a b - nP P * g a b := by
  have h10 := hP 1 0; have h20 := hP 2 0; have h30 := hP 3 0
  have h21 := hP 2 1; have h31 := hP 3 1; have h32 := hP 3 2
  fin_cases a <;> fin_cases b <;>
    simp [Ric, Riem, P2, nP, J, g, e, Fin.sum_univ_four, h10, h20, h30, h21, h31, h32] <;> ring

theorem X_eq (hP : ∀ a b, P a b = P b a) (h1 : ∀ a b c d, W a b c d = W b a d c)
    (h2 : ∀ a b c d, W a b c d = W c d a b) (a b : Fin 4) :
    X P W a b = 4 * P2 P a b - nP P * g a b - PW P W a b := by
  rw [← weyl_part P W hP h1 h2, ← schouten_part P hP]
  have : ∑ c, ∑ d, e c * e d * Riem P W d b c a * P d c
      = ∑ c, ∑ d, e c * e d * Riem P (fun _ _ _ _ => 0) d b c a * P d c
        + ∑ c, ∑ d, e c * e d * W d b c a * P d c := by
    rw [← sum_add_distrib]
    refine sum_congr rfl fun c _ => ?_
    rw [← sum_add_distrib]
    exact sum_congr rfl fun d _ => by unfold Riem; ring
  unfold X; rw [this]; ring

/-- The log term is one eighth of the Bach tensor: `4 h₄ = Bach / 2`. -/
theorem log_term_eq_bach (hP : ∀ a b, P a b = P b a) (h1 : ∀ a b c d, W a b c d = W b a d c)
    (h2 : ∀ a b c d, W a b c d = W c d a b) (a b : Fin 4) (BP DJ : ℝ) :
    2 * P2 P a b - (1 / 2) * (2 * DJ + 2 * X P W a b - BP - DJ) - nP P * g a b / 2
      = (BP - DJ - X P W a b + PW P W a b) / 2 := by
  linarith [X_eq P W hP h1 h2 a b]

end BachLogTerm
#print axioms BachLogTerm.log_term_eq_bach

// Declarative Quint specification for distributed lease & credit-solvency admission.
// The lifted policy_decide function is spliced at the marker line below by hl.lift.
module protocol_lease {
  type Obs = {
    event: str,
    actor: str,
    epoch_in_msg: int,
    cost: int,
    active_holder: str,
    active_epoch: int,
    ttl: int,
    reserve: int,
    liability: int,
    solvency_floor: int
  }

  type State = {
    active_holder: str,
    active_epoch: int,
    ttl: int,
    active_cost: int,
    reserve: int,
    liability: int,
    solvency_floor: int,
    mutex_broken: bool,
    starved_valid_acquire: bool
  }

  var state: State

  pure val ACTORS = Set("actor_a", "actor_b")
  pure val COSTS = Set(30, 50, 80)

  // __POLICY_DECIDE__

  pure def apply_step(s: State, ev: str, actor: str, ep: int, cost: int, dec: str): State = {
    if (ev == "tick") {
      if (s.ttl > 0) {
        val nttl = s.ttl - 1
        if (nttl == 0) {
          { ...s, ttl: 0, active_holder: "", liability: s.liability - s.active_cost, active_cost: 0 }
        } else {
          { ...s, ttl: nttl }
        }
      } else s
    } else {
      val is_valid_acq =
        (ev == "acquire") and (s.active_holder == "") and (ep > s.active_epoch) and
        (s.reserve - s.liability - cost >= s.solvency_floor)
      if (dec != "grant") {
        if (is_valid_acq) { ...s, starved_valid_acquire: true } else s
      } else if (ev == "acquire") {
        val bad = (s.active_holder != "") or (ep <= s.active_epoch)
        {
          ...s,
          active_holder: actor,
          active_epoch: if (ep > s.active_epoch) ep else s.active_epoch,
          ttl: 2,
          active_cost: cost,
          liability: s.liability + cost,
          mutex_broken: s.mutex_broken or bad
        }
      } else if (ev == "renew") {
        val bad = (s.active_holder == "") or (actor != s.active_holder) or (ep != s.active_epoch)
        if (bad) { ...s, mutex_broken: true } else { ...s, ttl: 2 }
      } else {
        // release
        val bad = (s.active_holder == "") or (actor != s.active_holder) or (ep != s.active_epoch)
        if (bad) {
          { ...s, mutex_broken: true }
        } else {
          { ...s, active_holder: "", ttl: 0, liability: s.liability - s.active_cost, active_cost: 0 }
        }
      }
    }
  }

  action init = {
    nondet res = oneOf(Set(60, 100))
    nondet ep0 = oneOf(Set(0, 1, 2))
    all {
      state' = {
        active_holder: "",
        active_epoch: ep0,
        ttl: 0,
        active_cost: 0,
        reserve: res,
        liability: 0,
        solvency_floor: 20,
        mutex_broken: false,
        starved_valid_acquire: false
      }
    }
  }

  // Arbitrary state satisfying `inv_inductive` for 1-step unbounded inductive verification.
  action init_inductive = {
    nondet holder = oneOf(Set("", "actor_a", "actor_b"))
    nondet ep = oneOf(0.to(5))
    nondet ttl_v = oneOf(0.to(2))
    nondet cost_v = oneOf(Set(0, 30, 50))
    nondet res = oneOf(Set(60, 100))
    all {
      if (holder == "") {
        and {
          cost_v == 0,
          ttl_v == 0
        }
      } else {
        and {
          cost_v > 0,
          ttl_v > 0,
          res - cost_v >= 20
        }
      },
      state' = {
        active_holder: holder,
        active_epoch: ep,
        ttl: ttl_v,
        active_cost: cost_v,
        reserve: res,
        liability: cost_v,
        solvency_floor: 20,
        mutex_broken: false,
        starved_valid_acquire: false
      }
    }
  }

  action dispatch(ev: str, actor: str, ep: int, cost: int): bool = {
    val obs: Obs = {
      event: ev,
      actor: actor,
      epoch_in_msg: ep,
      cost: cost,
      active_holder: state.active_holder,
      active_epoch: state.active_epoch,
      ttl: state.ttl,
      reserve: state.reserve,
      liability: state.liability,
      solvency_floor: state.solvency_floor
    }
    state' = apply_step(state, ev, actor, ep, cost, policy_decide(obs))
  }

  action step = any {
    all {
      nondet a = oneOf(ACTORS)
      nondet c = oneOf(COSTS)
      nondet dep = oneOf(Set(0, 1))
      dispatch("acquire", a, state.active_epoch + dep, c)
    },
    all {
      nondet a = oneOf(ACTORS)
      nondet dep = oneOf(Set(-1, 0))
      dispatch("renew", a, state.active_epoch + dep, 0)
    },
    all {
      nondet a = oneOf(ACTORS)
      nondet dep = oneOf(Set(-1, 0))
      dispatch("release", a, state.active_epoch + dep, 0)
    },
    {
      state' = apply_step(state, "tick", "", 0, 0, "deny")
    }
  }

  val inv_safety: bool =
    not(state.mutex_broken) and (state.reserve - state.liability >= state.solvency_floor)

  val inv_inductive: bool =
    inv_safety and
    (state.liability == state.active_cost) and
    (state.active_cost >= 0) and
    (state.ttl >= 0) and
    ((state.active_holder == "") iff (state.active_cost == 0)) and
    ((state.active_holder == "") iff (state.ttl == 0))

  val inv_non_starvation: bool = not(state.starved_valid_acquire)
}

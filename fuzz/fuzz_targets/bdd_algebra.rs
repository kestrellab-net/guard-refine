#![no_main]

use guard_refine::bdd::{BddLimits, BddManager, Edge};
use guard_refine::u256::U256;
use libfuzzer_sys::fuzz_target;

/// Independent 6-variable Boolean truth-table oracle stored as a 64-bit bitmask
/// (bit `m` represents the output on assignment `x_i = ((m >> i) & 1) != 0`).
fn var_mask(var: usize) -> u64 {
    let mut mask = 0u64;
    for m in 0..64 {
        if ((m >> var) & 1) != 0 {
            mask |= 1u64 << m;
        }
    }
    mask
}

fuzz_target!(|data: &[u8]| {
    let mut bdd = BddManager::new(
        6,
        BddLimits {
            max_nodes: 4_096,
            max_cache_entries: 4_096,
            max_operations: 50_000,
        },
    );

    let mut pool: Vec<(Edge, u64)> = vec![(Edge::FALSE, 0u64), (Edge::TRUE, u64::MAX)];
    for v in 0..6 {
        let e = bdd.var(v as u16).unwrap();
        pool.push((e, var_mask(v)));
    }

    let mut idx = 0usize;
    let mut overwrite_cursor = 8usize;
    while idx + 3 < data.len() {
        let op = data[idx] % 5;
        let a = pool[usize::from(data[idx + 1]) % pool.len()];
        let b = pool[usize::from(data[idx + 2]) % pool.len()];
        let c = pool[usize::from(data[idx + 3]) % pool.len()];
        idx += 4;

        let (res_edge, res_mask) = match op {
            0 => (Ok(bdd.not(a.0)), !a.1),
            1 => (bdd.and(a.0, b.0), a.1 & b.1),
            2 => (bdd.or(a.0, b.0), a.1 | b.1),
            3 => (bdd.xor(a.0, b.0), a.1 ^ b.1),
            _ => (bdd.ite(a.0, b.0, c.0), (a.1 & b.1) | (!a.1 & c.1)),
        };

        let Ok(edge) = res_edge else {
            break;
        };

        // Check independent truth-table equivalence across all 64 assignments.
        let mut eval_mask = 0u64;
        for m in 0..64 {
            let bits = [
                (m & 1) != 0,
                (m & 2) != 0,
                (m & 4) != 0,
                (m & 8) != 0,
                (m & 16) != 0,
                (m & 32) != 0,
            ];
            if bdd.eval(edge, &bits) {
                eval_mask |= 1u64 << m;
            }
        }
        assert_eq!(
            eval_mask, res_mask,
            "ROBDD eval diverged from independent 64-bit truth-table oracle"
        );
        assert_eq!(
            bdd.sat_count(edge).unwrap(),
            U256::from_u64(u64::from(res_mask.count_ones())),
            "sat_count diverged from truth-table popcount"
        );
        match bdd.any_sat_min_path(edge) {
            None => assert_eq!(res_mask, 0, "unsat ROBDD had non-empty truth table"),
            Some(w) => {
                let mut m = 0usize;
                for (bit, &val) in w.iter().enumerate() {
                    if val {
                        m |= 1 << bit;
                    }
                }
                assert_ne!(
                    (res_mask >> m) & 1,
                    0,
                    "witness failed independent truth-table oracle"
                );
            }
        }

        if pool.len() < 64 {
            pool.push((edge, res_mask));
        } else {
            pool[overwrite_cursor] = (edge, res_mask);
            overwrite_cursor = 8 + ((overwrite_cursor - 8 + 1) % 56);
        }
    }
});

//! Optional local Mugen page selector. Read Unicode scalar IDs on stdin and
//! return only page indices. No session, KV tensors, or file I/O.
use mugen_core::{
    selector::{BuiltinMinHashSelector, PageSelector},
    types::TierState,
};
use std::io::{self, BufRead};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut lines = io::stdin().lock().lines().map(|line| {
        line?
            .split_whitespace()
            .map(|v| v.parse::<u32>().map_err(io::Error::other))
            .collect::<io::Result<Vec<_>>>()
    });
    let query = lines.next().ok_or("missing query")??;
    let mut selector = BuiltinMinHashSelector::new();
    for (i, row) in lines.enumerate() {
        selector.on_page_evicted(i as u64, &row?, 0.0, TierState::Resident, 0);
    }
    for (id, _) in selector.rank_pages(&query, 0) {
        println!("{id}");
    }
    Ok(())
}

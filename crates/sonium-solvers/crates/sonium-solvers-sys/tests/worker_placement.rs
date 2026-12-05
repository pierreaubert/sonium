//! Live affinity and anonymous first-touch checks under an inherited Linux mask.
//!
//! The live checks skip when affinity is unavailable so ordinary test runs
//! stay host-agnostic. Set `SONIUM_REQUIRE_LIVE_AFFINITY=1` (e.g. in CI under
//! `taskset`) to turn every skip into a failure instead.

// Rust guideline compliant 2026-10-09

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;

use sonium_solvers_sys::topology::{
    AffinityStatus, MachineTopology, current_thread_affinity, parse_cpu_list, pin_current_thread_to,
};

fn require_live_affinity() -> bool {
    std::env::var_os("SONIUM_REQUIRE_LIVE_AFFINITY").is_some_and(|value| value == "1")
}

#[test]
fn constrained_workers_observe_affinity_and_first_touch() {
    let AffinityStatus::Applied { cpus: allowed } = current_thread_affinity() else {
        assert!(
            !require_live_affinity(),
            "SONIUM_REQUIRE_LIVE_AFFINITY=1 but current affinity is unavailable"
        );
        eprintln!("current affinity is unavailable; worker locality was not measured");
        return;
    };
    let host = MachineTopology::detect();
    // Select one allowed CPU from each of two NUMA nodes when possible.
    let mut cpus: Vec<_> = host
        .numa_nodes
        .iter()
        .filter_map(|node| node.logical_cpus.first().copied())
        .take(2)
        .collect();
    if cpus.len() < 2 {
        cpus = allowed.iter().copied().take(2).collect();
    }
    // Pin only the coordinating thread so the test runner keeps its own mask.
    std::thread::spawn(move || {
        let status = pin_current_thread_to(&cpus);
        if !status.is_applied() {
            assert!(
                !require_live_affinity(),
                "SONIUM_REQUIRE_LIVE_AFFINITY=1 but coordinator could not apply {cpus:?}; {status}"
            );
            eprintln!("coordinator could not apply {cpus:?}; {status}");
            return;
        }
        let constrained = MachineTopology::detect();
        let plan = constrained.placement_plan(cpus.len());
        let observations = std::thread::scope(|work| {
            let workers: Vec<_> = plan
                .workers
                .iter()
                .map(|placement| {
                    work.spawn(move || {
                        let applied = pin_current_thread_to(&placement.logical_cpus);
                        let observed = current_thread_affinity();
                        eprintln!(
                            "worker={} node={} requested={:?} applied={} observed={}",
                            placement.worker_index,
                            placement.numa_node_id,
                            placement.logical_cpus,
                            applied,
                            observed,
                        );
                        assert_eq!(applied, observed);
                        assert_eq!(
                            observed,
                            AffinityStatus::Applied {
                                cpus: placement.logical_cpus.clone()
                            }
                        );
                        let pages = touch_and_observe_pages();
                        eprintln!(
                            "worker={} first-touch pages={pages:?}",
                            placement.worker_index
                        );
                        assert!(
                            pages.is_some() || !require_live_affinity(),
                            "SONIUM_REQUIRE_LIVE_AFFINITY=1 but first-touch pages were not observable"
                        );
                        if let Some(pages) = &pages {
                            assert_eq!(pages.get(&placement.numa_node_id), Some(&N_PAGES));
                        }
                    })
                })
                .collect();
            for worker in workers {
                worker.join().unwrap();
            }
            let mut planned: Vec<_> = plan
                .workers
                .iter()
                .flat_map(|worker| worker.logical_cpus.iter().copied())
                .collect();
            planned.sort_unstable();
            planned
        });
        cpus.sort_unstable();
        assert_eq!(observations, cpus);
    })
    .join()
    .unwrap();
}

#[test]
fn applied_status_excludes_unavailable_cpus() {
    let AffinityStatus::Applied { cpus } = current_thread_affinity() else {
        return;
    };
    let Ok(online) = std::fs::read_to_string("/sys/devices/system/cpu/online") else {
        return;
    };
    let online = parse_cpu_list(&online);
    let Some(offline) = (0..libc::CPU_SETSIZE as usize).find(|cpu| !online.contains(cpu)) else {
        return;
    };
    let cpu = cpus[0];
    std::thread::spawn(move || {
        let applied = pin_current_thread_to(&[cpu, offline]);
        eprintln!("requested=[{cpu}, {offline}] applied={applied}");
        assert_eq!(applied, AffinityStatus::Applied { cpus: vec![cpu] });
        assert_eq!(applied, current_thread_affinity());
    })
    .join()
    .unwrap();
}

#[test]
fn out_of_range_cpu_returns_failed_status() {
    let cpu = libc::CPU_SETSIZE as usize;
    assert!(matches!(
        pin_current_thread_to(&[cpu]),
        AffinityStatus::Failed { cpus, .. } if cpus == [cpu]
    ));
}

const N_PAGES: usize = 64;

// Reserve a guard page on each side so /proc cannot aggregate this worker's
// region with an adjacent anonymous mapping from another worker.
fn touch_and_observe_pages() -> Option<BTreeMap<usize, usize>> {
    // SAFETY: sysconf is called with the page-size query and no pointers.
    let page_size = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).ok()?;
    let writable = N_PAGES * page_size;
    let length = writable + 2 * page_size;
    // SAFETY: mmap receives a null address hint and a valid anonymous mapping
    // request. The return value is checked before it is used.
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            length,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if base == libc::MAP_FAILED {
        return None;
    }
    // SAFETY: the data address is one page inside the mapped region.
    let data = unsafe { base.cast::<u8>().add(page_size) };
    // SAFETY: writable bytes at data are page-aligned and contained in the mapping.
    let result = if unsafe {
        libc::mprotect(data.cast(), writable, libc::PROT_READ | libc::PROT_WRITE)
    } == 0
    {
        for offset in (0..writable).step_by(page_size) {
            // SAFETY: each byte lies in the mapped, writable region owned by
            // this thread. The volatile store makes the page fault observable.
            unsafe { data.add(offset).write_volatile(1) };
        }
        pages_at(data as usize)
    } else {
        None
    };
    // SAFETY: base and length describe the still-live mapping from mmap.
    unsafe { libc::munmap(base, length) };
    result
}

fn pages_at(address: usize) -> Option<BTreeMap<usize, usize>> {
    let maps = std::fs::read_to_string("/proc/self/numa_maps").ok()?;
    let address = format!("{address:x}");
    let line = maps
        .lines()
        .find(|line| line.split_whitespace().next() == Some(&address))?;
    Some(
        line.split_whitespace()
            .filter_map(|field| {
                let (node, count) = field.strip_prefix('N')?.split_once('=')?;
                Some((node.parse().ok()?, count.parse().ok()?))
            })
            .collect(),
    )
}

//! Module tree for the native ACTIV transient driver, shared by the
//! development example and the QA gate binary.
// Rust guideline compliant 2026-02-21
#[path = "activation_contact.rs"]
pub mod contact;
#[path = "activation_contact_force.rs"]
pub mod contact_force;
#[path = "activation_contact_search.rs"]
pub mod contact_search;
#[path = "activation_dynamics.rs"]
pub mod dynamics;
#[path = "activation_element.rs"]
pub mod element;
#[path = "activation_energy.rs"]
pub mod energy;
#[path = "activation_eos.rs"]
pub mod eos;
#[path = "activation_events.rs"]
pub mod events;
#[path = "activation_hourglass.rs"]
pub mod hourglass;
#[path = "activation_material.rs"]
pub mod material;
#[path = "activation_model.rs"]
pub mod model;
#[path = "activation_viscosity.rs"]
pub mod viscosity;

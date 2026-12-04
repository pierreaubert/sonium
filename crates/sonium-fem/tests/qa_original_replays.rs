//! Native FEM comparisons against harvested reference histories.

#[path = "qa/support/axisymmetric_golden.rs"]
mod axisymmetric_golden;
#[path = "../../sonium-qa/bin/support/crash_box.rs"]
mod crash_box;
#[path = "qa/support/crash_box_golden.rs"]
mod crash_box_golden;
#[path = "qa/support/foam33_golden.rs"]
mod foam33_golden;
#[path = "qa/support/foam76_golden.rs"]
mod foam76_golden;
#[path = "qa/support/foam_material_golden.rs"]
mod foam_material_golden;
#[path = "qa/support/foam_spatial.rs"]
mod foam_spatial;
#[path = "qa/support/necking_bar.rs"]
mod necking_bar;
#[path = "qa/support/shell_plate_golden.rs"]
mod shell_plate_golden;

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn axisymmetric_cylinder() -> Result<(), String> {
    let result = axisymmetric_golden::run()?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn shell_plate() -> Result<(), String> {
    let result = shell_plate_golden::run()?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn crash_box_replay() -> Result<(), String> {
    let result = crash_box_golden::run()?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn necking_bar_replay() -> Result<(), String> {
    let result = necking_bar::run()?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn law51() -> Result<(), String> {
    let result = foam_material_golden::run_law51()?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn foam33() -> Result<(), String> {
    let result = foam33_golden::run()?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn foam76_compression() -> Result<(), String> {
    let result = foam76_golden::run(true)?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn foam76_tension() -> Result<(), String> {
    let result = foam76_golden::run(false)?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn foam33_mixed_spatial() -> Result<(), String> {
    let result = foam_spatial::run(true, false)?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn foam33_smooth_spatial() -> Result<(), String> {
    let result = foam_spatial::run(true, true)?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

#[test]
#[ignore = "external reference replay, also exercised by the QA release gate"]
fn foam76_spatial() -> Result<(), String> {
    let result = foam_spatial::run(false, false)?;
    result.to_json_line().map_err(|err| err.to_string())?;
    assert_eq!(result.status, sonium_qa_support::QaStatus::Passed);
    Ok(())
}

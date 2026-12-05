//! STEP (ISO 10303-21) surface import for single-solid enclosures.
//!
//! This is a deliberately bounded pure-Rust reader: a generic Part 21
//! entity parser (simple and complex instances, typed parameters,
//! aggregates) plus triangulation for the surface kinds enclosure CAD
//! actually exports — `PLANE`, `CYLINDRICAL_SURFACE`,
//! `CONICAL_SURFACE`, `SPHERICAL_SURFACE`, and `TOROIDAL_SURFACE`
//! faces bounded by `LINE`/`CIRCLE` edges, faceted B-rep
//! (`POLY_LOOP`), and AP242 `TRIANGULATED_FACE` tessellations.
//! Anything else (B-spline surfaces/curves, ellipse edges, assembly
//! `MAPPED_ITEM` transforms) fails closed with a typed
//! [`CadImportError::UnsupportedStepGeometry`] naming the entity, so a
//! customer file is either imported as authored or rejected with a
//! reason — never approximated silently.
//!
//! Units are read from the file's global unit context and must match
//! the caller-supplied scale (the [`super::cad_import`] contract: no
//! unit is ever guessed). Mismatch is
//! [`CadImportError::StepUnitMismatch`].
//!
//! Circular edges default to at most 10 degrees per segment. Callers can
//! also specify a chord tolerance in metres. Adjacent faces share samples.

// Rust guideline compliant 2026-02-21

use std::collections::HashMap;
use std::f64::consts::TAU;

use super::cad_import::{CadImportError, ear_clip_polygon, triangulate_loop_3d};
use super::types::Point;

const MAX_ARC_SEGMENTS: usize = 720;

/// Maximum angular step when faceting circular edges, in radians.
///
/// Ten degrees matches typical CAD tessellation defaults and keeps
/// the chord error at a 65 mm driver cutout below 0.25 mm.
const MAX_ARC_STEP_RAD: f64 = 0.174_532_925_199_432_95; // 10 degrees

/// What STEP extraction found in the file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport {
    /// Length scale declared by the file, in metres per unit.
    pub file_scale_m: f64,
    /// Entity instances parsed in the DATA section.
    pub entities: usize,
    /// Closed/open shells triangulated.
    pub shells: usize,
    /// Tessellated faces triangulated directly.
    pub tessellated_faces: usize,
    /// Faces triangulated from analytic surfaces.
    pub analytic_faces: usize,
}

/// One Part 21 parameter value.
#[derive(Debug, Clone, PartialEq)]
enum Param {
    /// `$` (null) or `*` (omitted).
    Null,
    /// Integer literal.
    Int(i64),
    /// Real literal.
    Real(f64),
    /// Quoted string literal (doubled-quote escapes resolved).
    Str(String),
    /// Enumeration literal, stored without the dots.
    Enum(String),
    /// `#id` entity reference.
    Ref(usize),
    /// Parenthesised aggregate.
    List(Vec<Param>),
    /// `NAME(param)` typed parameter.
    Typed(String, Box<Param>),
}

impl Param {
    fn as_f64(&self) -> Option<f64> {
        match self {
            Param::Int(value) => Some(*value as f64),
            Param::Real(value) => Some(*value),
            Param::Typed(_, inner) => inner.as_f64(),
            _ => None,
        }
    }

    fn as_ref_id(&self) -> Option<usize> {
        match self {
            Param::Ref(id) => Some(*id),
            _ => None,
        }
    }

    fn as_list(&self) -> Option<&[Param]> {
        match self {
            Param::List(items) => Some(items),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Param::Enum(name) if name == "T" => Some(true),
            Param::Enum(name) if name == "F" => Some(false),
            _ => None,
        }
    }
}

/// One entity instance: either simple or a complex `(A(..) B(..))`.
#[derive(Debug, Clone, PartialEq)]
struct Entity {
    /// `(type name, parameters)` parts; one entry when simple.
    parts: Vec<(String, Vec<Param>)>,
}

impl Entity {
    fn has_type(&self, name: &str) -> bool {
        self.parts.iter().any(|(part, _)| part == name)
    }

    fn params(&self, name: &str) -> Option<&[Param]> {
        self.parts
            .iter()
            .find(|(part, _)| part == name)
            .map(|(_, params)| params.as_slice())
    }

    fn primary_params(&self) -> &[Param] {
        self.parts.first().map_or(&[], |(_, params)| params)
    }
}

struct StepFile {
    entities: HashMap<usize, Entity>,
    by_type: HashMap<String, Vec<usize>>,
}

impl StepFile {
    fn get(&self, id: usize) -> Result<&Entity, CadImportError> {
        self.entities.get(&id).ok_or_else(|| {
            CadImportError::InvalidGeometry(format!("STEP reference #{id} is not defined"))
        })
    }

    fn ids_of_type(&self, name: &str) -> &[usize] {
        self.by_type.get(name).map_or(&[], Vec::as_slice)
    }
}

/// Parses the DATA section of a Part 21 file into an entity graph.
fn parse_part21(bytes: &[u8]) -> Result<StepFile, CadImportError> {
    let text = core::str::from_utf8(bytes)
        .map_err(|_| CadImportError::InvalidGeometry("STEP payload is not UTF-8".to_owned()))?;
    let mut parser = Parser {
        chars: text.chars().collect(),
        pos: 0,
    };
    parser.expect_keyword("ISO-10303-21")?;
    parser.expect_char(';')?;
    // Skip sections until DATA; collect instances there.
    let mut entities: HashMap<usize, Entity> = HashMap::new();
    let mut in_data = false;
    loop {
        parser.skip_ws_comments();
        if parser.at_end() {
            break;
        }
        if parser.peek_is('#') {
            if !in_data {
                return Err(parser.error("entity instance outside the DATA section"));
            }
            parser.pos += 1;
            let id = parser.parse_unsigned()?;
            parser.expect_char('=')?;
            let entity = parser.parse_entity_body()?;
            parser.expect_char(';')?;
            if entities.insert(id, entity).is_some() {
                return Err(CadImportError::InvalidGeometry(format!(
                    "duplicate STEP entity #{id}"
                )));
            }
            continue;
        }
        let keyword = parser.parse_name()?;
        match keyword.as_str() {
            "HEADER" | "DATA" => {
                // Section headers may carry a parenthesised name list.
                parser.skip_ws_comments();
                if parser.peek_is('(') {
                    parser.parse_param()?;
                }
                parser.expect_char(';')?;
                in_data = keyword == "DATA";
            }
            "ENDSEC" => {
                parser.expect_char(';')?;
                in_data = false;
            }
            "END-ISO-10303-21" => {
                parser.expect_char(';')?;
                break;
            }
            _ => {
                // Header records such as FILE_DESCRIPTION(...); — skip
                // one balanced record terminated by ';'.
                parser.skip_record()?;
            }
        }
    }
    if entities.is_empty() {
        return Err(CadImportError::InvalidGeometry(
            "STEP DATA section contains no entity instances".to_owned(),
        ));
    }
    let mut by_type: HashMap<String, Vec<usize>> = HashMap::new();
    let mut ids: Vec<usize> = entities.keys().copied().collect();
    ids.sort_unstable();
    for id in ids {
        if let Some(entity) = entities.get(&id) {
            for (name, _) in &entity.parts {
                by_type.entry(name.clone()).or_default().push(id);
            }
        }
    }
    Ok(StepFile { entities, by_type })
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn error(&self, message: &str) -> CadImportError {
        CadImportError::InvalidGeometry(format!(
            "STEP parse error at character {}: {message}",
            self.pos
        ))
    }

    fn at_end(&self) -> bool {
        self.pos >= self.chars.len()
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_is(&self, expected: char) -> bool {
        self.peek() == Some(expected)
    }

    fn skip_ws_comments(&mut self) {
        loop {
            while self.peek().is_some_and(char::is_whitespace) {
                self.pos += 1;
            }
            if self.peek() == Some('/') && self.chars.get(self.pos + 1).copied() == Some('*') {
                self.pos += 2;
                while self.pos + 1 < self.chars.len()
                    && !(self.chars[self.pos] == '*' && self.chars[self.pos + 1] == '/')
                {
                    self.pos += 1;
                }
                self.pos = (self.pos + 2).min(self.chars.len());
                continue;
            }
            break;
        }
    }

    fn expect_char(&mut self, expected: char) -> Result<(), CadImportError> {
        self.skip_ws_comments();
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.error(&format!("expected {expected:?}")))
        }
    }

    fn expect_keyword(&mut self, keyword: &str) -> Result<(), CadImportError> {
        let found = self.parse_name()?;
        if found == keyword {
            Ok(())
        } else {
            Err(self.error(&format!("expected {keyword}, found {found}")))
        }
    }

    fn parse_name(&mut self) -> Result<String, CadImportError> {
        self.skip_ws_comments();
        let start = self.pos;
        while self
            .peek()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.error("expected a keyword or entity name"));
        }
        Ok(self.chars[start..self.pos]
            .iter()
            .collect::<String>()
            .to_uppercase())
    }

    fn parse_unsigned(&mut self) -> Result<usize, CadImportError> {
        self.skip_ws_comments();
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.error("expected an entity id"));
        }
        self.chars[start..self.pos]
            .iter()
            .collect::<String>()
            .parse::<usize>()
            .map_err(|_| self.error("entity id out of range"))
    }

    fn skip_record(&mut self) -> Result<(), CadImportError> {
        // Skip until ';' at parenthesis depth 0, honouring strings.
        let mut depth = 0i64;
        while let Some(c) = self.peek() {
            match c {
                '\'' => {
                    self.parse_string()?;
                }
                '(' => {
                    depth += 1;
                    self.pos += 1;
                }
                ')' => {
                    depth -= 1;
                    self.pos += 1;
                }
                ';' if depth == 0 => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => self.pos += 1,
            }
        }
        Err(self.error("unterminated record"))
    }

    fn parse_string(&mut self) -> Result<String, CadImportError> {
        // Current char is the opening quote.
        self.pos += 1;
        let mut out = String::new();
        loop {
            let Some(c) = self.peek() else {
                return Err(self.error("unterminated string"));
            };
            self.pos += 1;
            if c == '\'' {
                if self.peek() == Some('\'') {
                    self.pos += 1;
                    out.push('\'');
                    continue;
                }
                return Ok(out);
            }
            out.push(c);
        }
    }

    fn parse_entity_body(&mut self) -> Result<Entity, CadImportError> {
        self.skip_ws_comments();
        if self.peek_is('(') {
            // Complex instance: '(' SIMPLE+ ')'.
            self.pos += 1;
            let mut parts = Vec::new();
            loop {
                self.skip_ws_comments();
                if self.peek_is(')') {
                    self.pos += 1;
                    break;
                }
                let name = self.parse_name()?;
                let params = self.parse_param_list()?;
                parts.push((name, params));
            }
            if parts.is_empty() {
                return Err(self.error("empty complex entity instance"));
            }
            Ok(Entity { parts })
        } else {
            let name = self.parse_name()?;
            let params = self.parse_param_list()?;
            Ok(Entity {
                parts: vec![(name, params)],
            })
        }
    }

    fn parse_param_list(&mut self) -> Result<Vec<Param>, CadImportError> {
        self.expect_char('(')?;
        let mut params = Vec::new();
        self.skip_ws_comments();
        if self.peek_is(')') {
            self.pos += 1;
            return Ok(params);
        }
        loop {
            params.push(self.parse_param()?);
            self.skip_ws_comments();
            match self.peek() {
                Some(',') => self.pos += 1,
                Some(')') => {
                    self.pos += 1;
                    return Ok(params);
                }
                _ => return Err(self.error("expected ',' or ')' in parameter list")),
            }
        }
    }

    fn parse_param(&mut self) -> Result<Param, CadImportError> {
        self.skip_ws_comments();
        match self.peek() {
            Some('$') | Some('*') => {
                self.pos += 1;
                Ok(Param::Null)
            }
            Some('#') => {
                self.pos += 1;
                Ok(Param::Ref(self.parse_unsigned()?))
            }
            Some('\'') => Ok(Param::Str(self.parse_string()?)),
            Some('.') => {
                self.pos += 1;
                let name = self.parse_name()?;
                self.expect_char('.')?;
                Ok(Param::Enum(name))
            }
            Some('(') => Ok(Param::List(self.parse_param_list()?)),
            Some(c) if c.is_ascii_digit() || c == '-' || c == '+' => self.parse_number(),
            Some(c) if c.is_ascii_alphabetic() => {
                let name = self.parse_name()?;
                self.skip_ws_comments();
                if self.peek_is('(') {
                    self.pos += 1;
                    let inner = self.parse_param()?;
                    self.expect_char(')')?;
                    Ok(Param::Typed(name, Box::new(inner)))
                } else {
                    Err(self.error(&format!("unexpected bare keyword {name} as parameter")))
                }
            }
            _ => Err(self.error("unexpected character in parameter")),
        }
    }

    fn parse_number(&mut self) -> Result<Param, CadImportError> {
        let start = self.pos;
        if matches!(self.peek(), Some('-' | '+')) {
            self.pos += 1;
        }
        let mut is_real = false;
        while let Some(c) = self.peek() {
            match c {
                '0'..='9' => self.pos += 1,
                '.' => {
                    is_real = true;
                    self.pos += 1;
                }
                'E' | 'e' => {
                    is_real = true;
                    self.pos += 1;
                    if matches!(self.peek(), Some('-' | '+')) {
                        self.pos += 1;
                    }
                }
                _ => break,
            }
        }
        let text: String = self.chars[start..self.pos].iter().collect();
        if is_real {
            text.parse::<f64>()
                .map(Param::Real)
                .map_err(|_| self.error(&format!("bad real literal {text}")))
        } else {
            text.parse::<i64>()
                .map(Param::Int)
                .map_err(|_| self.error(&format!("bad integer literal {text}")))
        }
    }
}

// ---------------------------------------------------------------------------
// Geometry extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Placement {
    origin: [f64; 3],
    x: [f64; 3],
    y: [f64; 3],
    z: [f64; 3],
}

impl Placement {
    fn point(&self, u: f64, v: f64, w: f64) -> [f64; 3] {
        [
            self.origin[0] + u * self.x[0] + v * self.y[0] + w * self.z[0],
            self.origin[1] + u * self.x[1] + v * self.y[1] + w * self.z[1],
            self.origin[2] + u * self.x[2] + v * self.y[2] + w * self.z[2],
        ]
    }

    fn local(&self, p: [f64; 3]) -> [f64; 3] {
        let d = [
            p[0] - self.origin[0],
            p[1] - self.origin[1],
            p[2] - self.origin[2],
        ];
        [dot3(d, self.x), dot3(d, self.y), dot3(d, self.z)]
    }
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn normalize3(v: [f64; 3]) -> Option<[f64; 3]> {
    let len = dot3(v, v).sqrt();
    if len > 0.0 && len.is_finite() {
        Some([v[0] / len, v[1] / len, v[2] / len])
    } else {
        None
    }
}

struct Extractor<'a> {
    chord_tolerance_m: Option<f64>,
    file: &'a StepFile,
    /// Metres per file length unit.
    scale: f64,
    nodes: Vec<Point>,
    /// CARTESIAN_POINT entity id -> node index.
    point_nodes: HashMap<usize, usize>,
    /// EDGE_CURVE entity id -> sampled nodes from start to end.
    edge_samples: HashMap<usize, Vec<usize>>,
    triangles: Vec<[usize; 3]>,
    shells: usize,
    tessellated_faces: usize,
    analytic_faces: usize,
}

impl Extractor<'_> {
    fn param_ref(
        &self,
        params: &[Param],
        index: usize,
        what: &str,
    ) -> Result<usize, CadImportError> {
        params.get(index).and_then(Param::as_ref_id).ok_or_else(|| {
            CadImportError::InvalidGeometry(format!(
                "STEP {what} parameter {index} is not a reference"
            ))
        })
    }

    fn cartesian_point_raw(&self, id: usize) -> Result<[f64; 3], CadImportError> {
        let entity = self.file.get(id)?;
        let params = entity.params("CARTESIAN_POINT").ok_or_else(|| {
            CadImportError::InvalidGeometry(format!("STEP entity #{id} is not a CARTESIAN_POINT"))
        })?;
        let coords = params.get(1).and_then(Param::as_list).ok_or_else(|| {
            CadImportError::InvalidGeometry(format!("CARTESIAN_POINT #{id} has no coordinate list"))
        })?;
        if coords.len() != 3 {
            return Err(CadImportError::InvalidGeometry(format!(
                "CARTESIAN_POINT #{id} has {} coordinates, expected 3",
                coords.len()
            )));
        }
        let mut out = [0.0; 3];
        for axis in 0..3 {
            out[axis] = coords[axis].as_f64().ok_or_else(|| {
                CadImportError::InvalidGeometry(format!(
                    "CARTESIAN_POINT #{id} coordinate {axis} is not numeric"
                ))
            })?;
            if !out[axis].is_finite() {
                return Err(CadImportError::InvalidGeometry(format!(
                    "CARTESIAN_POINT #{id} coordinate {axis} is not finite"
                )));
            }
        }
        Ok(out)
    }

    fn node_for_point(&mut self, id: usize) -> Result<usize, CadImportError> {
        if let Some(&index) = self.point_nodes.get(&id) {
            return Ok(index);
        }
        let raw = self.cartesian_point_raw(id)?;
        let index = self.push_node(raw);
        self.point_nodes.insert(id, index);
        Ok(index)
    }

    fn push_node(&mut self, raw: [f64; 3]) -> usize {
        self.nodes.push(Point {
            x: raw[0] * self.scale,
            y: raw[1] * self.scale,
            z: raw[2] * self.scale,
        });
        self.nodes.len() - 1
    }

    fn direction(&self, id: usize) -> Result<[f64; 3], CadImportError> {
        let entity = self.file.get(id)?;
        let params = entity.params("DIRECTION").ok_or_else(|| {
            CadImportError::InvalidGeometry(format!("STEP entity #{id} is not a DIRECTION"))
        })?;
        let ratios = params.get(1).and_then(Param::as_list).ok_or_else(|| {
            CadImportError::InvalidGeometry(format!("DIRECTION #{id} has no ratios"))
        })?;
        if ratios.len() != 3 {
            return Err(CadImportError::InvalidGeometry(format!(
                "DIRECTION #{id} has {} ratios, expected 3",
                ratios.len()
            )));
        }
        let mut out = [0.0; 3];
        for axis in 0..3 {
            out[axis] = ratios[axis].as_f64().ok_or_else(|| {
                CadImportError::InvalidGeometry(format!("DIRECTION #{id} ratio {axis} not numeric"))
            })?;
        }
        normalize3(out).ok_or_else(|| {
            CadImportError::InvalidGeometry(format!("DIRECTION #{id} is the zero vector"))
        })
    }

    fn placement(&self, id: usize) -> Result<Placement, CadImportError> {
        let entity = self.file.get(id)?;
        if entity.has_type("AXIS1_PLACEMENT") {
            let params = entity.primary_params();
            let origin_id = self.param_ref(params, 1, "AXIS1_PLACEMENT location")?;
            let origin = self.cartesian_point_raw(origin_id)?;
            let z = match params.get(2).and_then(Param::as_ref_id) {
                Some(dir_id) => self.direction(dir_id)?,
                None => [0.0, 0.0, 1.0],
            };
            let helper = if z[2].abs() < 0.9 {
                [0.0, 0.0, 1.0]
            } else {
                [1.0, 0.0, 0.0]
            };
            let x = normalize3(cross3(helper, z)).unwrap_or([1.0, 0.0, 0.0]);
            let y = cross3(z, x);
            return Ok(Placement { origin, x, y, z });
        }
        let params = entity.params("AXIS2_PLACEMENT_3D").ok_or_else(|| {
            CadImportError::UnsupportedStepGeometry(format!(
                "placement entity #{id} is not AXIS2_PLACEMENT_3D"
            ))
        })?;
        let origin_id = self.param_ref(params, 1, "AXIS2_PLACEMENT_3D location")?;
        let origin = self.cartesian_point_raw(origin_id)?;
        let z = match params.get(2).and_then(Param::as_ref_id) {
            Some(dir_id) => self.direction(dir_id)?,
            None => [0.0, 0.0, 1.0],
        };
        let x_hint = match params.get(3).and_then(Param::as_ref_id) {
            Some(dir_id) => self.direction(dir_id)?,
            None => [1.0, 0.0, 0.0],
        };
        // Orthogonalise the reference direction against the axis.
        let proj = dot3(x_hint, z);
        let x_raw = [
            x_hint[0] - proj * z[0],
            x_hint[1] - proj * z[1],
            x_hint[2] - proj * z[2],
        ];
        let x = normalize3(x_raw).ok_or_else(|| {
            CadImportError::InvalidGeometry(format!(
                "AXIS2_PLACEMENT_3D #{id} reference direction is parallel to its axis"
            ))
        })?;
        let y = cross3(z, x);
        Ok(Placement { origin, x, y, z })
    }

    fn vertex_point_node(&mut self, vertex_id: usize) -> Result<usize, CadImportError> {
        let entity = self.file.get(vertex_id)?;
        let params = entity.params("VERTEX_POINT").ok_or_else(|| {
            CadImportError::InvalidGeometry(format!(
                "STEP entity #{vertex_id} is not a VERTEX_POINT"
            ))
        })?;
        let point_id = self.param_ref(params, 1, "VERTEX_POINT geometry")?;
        self.node_for_point(point_id)
    }

    /// Sampled nodes along one EDGE_CURVE, from its start to its end.
    fn edge_samples(&mut self, edge_id: usize) -> Result<Vec<usize>, CadImportError> {
        if let Some(samples) = self.edge_samples.get(&edge_id) {
            return Ok(samples.clone());
        }
        let entity = self.file.get(edge_id)?.clone();
        let params = entity.params("EDGE_CURVE").ok_or_else(|| {
            CadImportError::InvalidGeometry(format!("STEP entity #{edge_id} is not an EDGE_CURVE"))
        })?;
        let start_vertex = self.param_ref(params, 1, "EDGE_CURVE start")?;
        let end_vertex = self.param_ref(params, 2, "EDGE_CURVE end")?;
        let geometry_id = self.param_ref(params, 3, "EDGE_CURVE geometry")?;
        let start_node = self.vertex_point_node(start_vertex)?;
        let end_node = self.vertex_point_node(end_vertex)?;
        let geometry = self.file.get(geometry_id)?.clone();
        let mut samples = vec![start_node];
        if geometry.has_type("LINE") {
            // Endpoints only; the loop walk supplies the end vertex.
        } else if geometry.has_type("CIRCLE") {
            let circle = geometry.params("CIRCLE").unwrap_or_default();
            let placement_id = self.param_ref(circle, 1, "CIRCLE placement")?;
            let placement = self.placement(placement_id)?;
            let radius = circle.get(2).and_then(Param::as_f64).ok_or_else(|| {
                CadImportError::InvalidGeometry("CIRCLE radius is not numeric".to_owned())
            })?;
            if radius <= 0.0 || !radius.is_finite() {
                return Err(CadImportError::InvalidGeometry(format!(
                    "CIRCLE radius must be positive, got {radius}"
                )));
            }
            let start_raw = self.node_raw(start_node);
            let end_raw = self.node_raw(end_node);
            let angle_of = |p: [f64; 3]| -> f64 {
                let local = placement.local(p);
                local[1].atan2(local[0])
            };
            let start_angle = angle_of(start_raw);
            let mut sweep = angle_of(end_raw) - start_angle;
            // The curve sense agrees with start->end when same_sense
            // is .T.; circles parametrise counter-clockwise about the
            // placement axis either way, so choose the CCW sweep when
            // the senses agree and the CW sweep otherwise.
            let same_sense = params.get(4).and_then(Param::as_bool).unwrap_or(true);
            if same_sense {
                while sweep <= 0.0 {
                    sweep += TAU;
                }
            } else {
                while sweep >= 0.0 {
                    sweep -= TAU;
                }
            }
            if start_node == end_node {
                sweep = if same_sense { TAU } else { -TAU };
            }
            let mut step = MAX_ARC_STEP_RAD;
            if let Some(tolerance) = self.chord_tolerance_m {
                // Sagitta is 2R sin²(step/4). Invert that form to avoid
                // cancellation when tolerance is small relative to radius.
                let radius_m = radius * self.scale;
                let sin_quarter_step = (0.5 * (tolerance / radius_m)).min(1.0).sqrt();
                step = step.min(4.0 * sin_quarter_step.asin());
            }
            let segments = (sweep.abs() / step).ceil() as usize;
            if segments > MAX_ARC_SEGMENTS {
                return Err(CadImportError::UnsupportedStepGeometry(format!(
                    "circular edge #{edge_id} needs {segments} segments for the chord tolerance; limit is {MAX_ARC_SEGMENTS}"
                )));
            }
            let segments = segments.max(1);
            for step in 1..segments {
                let angle = start_angle + sweep * (step as f64 / segments as f64);
                let raw = placement.point(radius * angle.cos(), radius * angle.sin(), 0.0);
                samples.push(self.push_node(raw));
            }
        } else {
            let kind = geometry
                .parts
                .first()
                .map_or("?".to_owned(), |(name, _)| name.clone());
            return Err(CadImportError::UnsupportedStepGeometry(format!(
                "edge curve {kind} (#{geometry_id}); supported: LINE, CIRCLE"
            )));
        }
        samples.push(end_node);
        self.edge_samples.insert(edge_id, samples.clone());
        Ok(samples)
    }

    /// Node position in file units (undoes the extraction scale).
    fn node_raw(&self, node: usize) -> [f64; 3] {
        let p = self.nodes[node];
        [p.x / self.scale, p.y / self.scale, p.z / self.scale]
    }

    /// Ordered loop nodes for one FACE_BOUND-like entity.
    fn loop_nodes(&mut self, bound_id: usize) -> Result<Vec<usize>, CadImportError> {
        let bound = self.file.get(bound_id)?.clone();
        let bound_params = bound.primary_params();
        let loop_id = self.param_ref(bound_params, 1, "face bound loop")?;
        let orientation = bound_params.get(2).and_then(Param::as_bool).unwrap_or(true);
        let loop_entity = self.file.get(loop_id)?.clone();
        let mut nodes: Vec<usize> = Vec::new();
        if loop_entity.has_type("POLY_LOOP") {
            let params = loop_entity.params("POLY_LOOP").unwrap_or_default();
            let points = params.get(1).and_then(Param::as_list).ok_or_else(|| {
                CadImportError::InvalidGeometry("POLY_LOOP has no point list".to_owned())
            })?;
            for point in points {
                let point_id = point.as_ref_id().ok_or_else(|| {
                    CadImportError::InvalidGeometry(
                        "POLY_LOOP entry is not a point reference".to_owned(),
                    )
                })?;
                // Faceted B-rep loops reference CARTESIAN_POINTs
                // directly; tolerate VERTEX_POINT wrappers too.
                let target = self.file.get(point_id)?;
                let node = if target.has_type("VERTEX_POINT") {
                    self.vertex_point_node(point_id)?
                } else {
                    self.node_for_point(point_id)?
                };
                nodes.push(node);
            }
        } else if loop_entity.has_type("EDGE_LOOP") {
            let params = loop_entity.params("EDGE_LOOP").unwrap_or_default();
            let oriented = params.get(1).and_then(Param::as_list).ok_or_else(|| {
                CadImportError::InvalidGeometry("EDGE_LOOP has no edge list".to_owned())
            })?;
            for entry in oriented {
                let oriented_id = entry.as_ref_id().ok_or_else(|| {
                    CadImportError::InvalidGeometry("EDGE_LOOP entry is not a reference".to_owned())
                })?;
                let oriented_entity = self.file.get(oriented_id)?.clone();
                let oparams = oriented_entity.params("ORIENTED_EDGE").ok_or_else(|| {
                    CadImportError::InvalidGeometry(format!(
                        "STEP entity #{oriented_id} is not an ORIENTED_EDGE"
                    ))
                })?;
                let edge_id = self.param_ref(oparams, 3, "ORIENTED_EDGE element")?;
                let forward = oparams.get(4).and_then(Param::as_bool).unwrap_or(true);
                let mut samples = self.edge_samples(edge_id)?;
                if !forward {
                    samples.reverse();
                }
                // Contribute every sample except the closing end;
                // the next edge starts there.
                for &sample in &samples[..samples.len().saturating_sub(1)] {
                    if nodes.last() != Some(&sample) {
                        nodes.push(sample);
                    }
                }
            }
        } else {
            let kind = loop_entity
                .parts
                .first()
                .map_or("?".to_owned(), |(name, _)| name.clone());
            return Err(CadImportError::UnsupportedStepGeometry(format!(
                "face loop {kind} (#{loop_id}); supported: POLY_LOOP, EDGE_LOOP"
            )));
        }
        // A closed loop may repeat its first vertex at the end.
        if nodes.len() > 1 && nodes.first() == nodes.last() {
            nodes.pop();
        }
        if !orientation {
            nodes.reverse();
        }
        if nodes.len() < 3 {
            return Err(CadImportError::InvalidGeometry(
                "STEP face loop has fewer than 3 vertices".to_owned(),
            ));
        }
        Ok(nodes)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum SurfaceKind {
    Plane,
    Cylindrical { radius: f64 },
    Conical { radius: f64, semi_angle_rad: f64 },
    Spherical { radius: f64 },
    Toroidal { major: f64, minor: f64 },
}

impl SurfaceKind {
    /// Maps a raw (file-unit) point to surface UV in length units.
    fn uv_of(&self, placement: &Placement, raw: [f64; 3]) -> [f64; 2] {
        let local = placement.local(raw);
        match *self {
            SurfaceKind::Plane => [local[0], local[1]],
            SurfaceKind::Cylindrical { radius } => [local[1].atan2(local[0]) * radius, local[2]],
            SurfaceKind::Conical {
                radius,
                semi_angle_rad,
            } => {
                let r = radius + local[2] * semi_angle_rad.tan();
                [local[1].atan2(local[0]) * r.max(radius), local[2]]
            }
            SurfaceKind::Spherical { radius } => {
                let phi = (local[2] / radius).clamp(-1.0, 1.0).asin();
                [local[1].atan2(local[0]) * radius, phi * radius]
            }
            SurfaceKind::Toroidal { major, minor } => {
                let theta = local[1].atan2(local[0]);
                let radial = (local[0] * local[0] + local[1] * local[1]).sqrt();
                let tube = (local[2]).atan2(radial - major);
                [theta * major, tube * minor]
            }
        }
    }

    /// U period in UV length units, when the surface wraps.
    fn u_period(&self) -> Option<f64> {
        match *self {
            SurfaceKind::Plane => None,
            SurfaceKind::Cylindrical { radius } => Some(TAU * radius),
            SurfaceKind::Conical { radius, .. } => Some(TAU * radius),
            SurfaceKind::Spherical { radius } => Some(TAU * radius),
            SurfaceKind::Toroidal { major, .. } => Some(TAU * major),
        }
    }
}

impl Extractor<'_> {
    fn surface_of(&self, surface_id: usize) -> Result<(Placement, SurfaceKind), CadImportError> {
        let entity = self.file.get(surface_id)?;
        let (kind_name, params) = entity
            .parts
            .first()
            .map(|(name, params)| (name.as_str(), params.as_slice()))
            .ok_or_else(|| CadImportError::InvalidGeometry("empty surface entity".to_owned()))?;
        // Reject unsupported kinds before touching their parameters,
        // whose layout differs from the supported quadrics.
        if !matches!(
            kind_name,
            "PLANE"
                | "CYLINDRICAL_SURFACE"
                | "CONICAL_SURFACE"
                | "SPHERICAL_SURFACE"
                | "TOROIDAL_SURFACE"
        ) {
            return Err(CadImportError::UnsupportedStepGeometry(format!(
                "surface {kind_name} (#{surface_id}); supported: PLANE, CYLINDRICAL_SURFACE, \
                 CONICAL_SURFACE, SPHERICAL_SURFACE, TOROIDAL_SURFACE"
            )));
        }
        let placement_id = self.param_ref(params, 1, "surface placement")?;
        let placement = self.placement(placement_id)?;
        let positive = |index: usize, what: &str| -> Result<f64, CadImportError> {
            let value = params
                .get(index)
                .and_then(Param::as_f64)
                .ok_or_else(|| CadImportError::InvalidGeometry(format!("{what} is not numeric")))?;
            if value > 0.0 && value.is_finite() {
                Ok(value)
            } else {
                Err(CadImportError::InvalidGeometry(format!(
                    "{what} must be positive, got {value}"
                )))
            }
        };
        let kind = match kind_name {
            "PLANE" => SurfaceKind::Plane,
            "CYLINDRICAL_SURFACE" => SurfaceKind::Cylindrical {
                radius: positive(2, "CYLINDRICAL_SURFACE radius")?,
            },
            "CONICAL_SURFACE" => SurfaceKind::Conical {
                radius: positive(2, "CONICAL_SURFACE radius")?,
                semi_angle_rad: {
                    let deg = params.get(3).and_then(Param::as_f64).ok_or_else(|| {
                        CadImportError::InvalidGeometry(
                            "CONICAL_SURFACE semi-angle is not numeric".to_owned(),
                        )
                    })?;
                    // STEP angles are stored in radians as measures;
                    // tolerate degree-valued exports by range.
                    if deg.abs() > std::f64::consts::FRAC_PI_2 {
                        deg.to_radians()
                    } else {
                        deg
                    }
                },
            },
            "SPHERICAL_SURFACE" => SurfaceKind::Spherical {
                radius: positive(2, "SPHERICAL_SURFACE radius")?,
            },
            "TOROIDAL_SURFACE" => SurfaceKind::Toroidal {
                major: positive(2, "TOROIDAL_SURFACE major radius")?,
                minor: positive(3, "TOROIDAL_SURFACE minor radius")?,
            },
            other => {
                return Err(CadImportError::UnsupportedStepGeometry(format!(
                    "surface {other} (#{surface_id}); supported: PLANE, CYLINDRICAL_SURFACE, \
                     CONICAL_SURFACE, SPHERICAL_SURFACE, TOROIDAL_SURFACE"
                )));
            }
        };
        Ok((placement, kind))
    }

    fn triangulate_advanced_face(&mut self, face_id: usize) -> Result<(), CadImportError> {
        let face = self.file.get(face_id)?.clone();
        let params = face.primary_params();
        let bounds = params.get(1).and_then(Param::as_list).ok_or_else(|| {
            CadImportError::InvalidGeometry("ADVANCED_FACE has no bounds list".to_owned())
        })?;
        let surface_id = self.param_ref(params, 2, "ADVANCED_FACE surface")?;
        let same_sense = params.get(3).and_then(Param::as_bool).unwrap_or(true);
        let (placement, kind) = self.surface_of(surface_id)?;

        let mut outer: Option<Vec<usize>> = None;
        let mut holes: Vec<Vec<usize>> = Vec::new();
        for bound_param in bounds {
            let bound_id = bound_param.as_ref_id().ok_or_else(|| {
                CadImportError::InvalidGeometry("ADVANCED_FACE bound is not a reference".to_owned())
            })?;
            let is_outer = self.file.get(bound_id)?.has_type("FACE_OUTER_BOUND");
            let loop_nodes = self.loop_nodes(bound_id)?;
            if is_outer || outer.is_none() {
                if let Some(previous) = outer.replace(loop_nodes) {
                    holes.push(previous);
                }
            } else {
                holes.push(loop_nodes);
            }
        }
        let Some(outer) = outer else {
            return Err(CadImportError::InvalidGeometry(
                "ADVANCED_FACE has no outer bound".to_owned(),
            ));
        };

        // Convert loops to UV, unwrapping U continuity per loop.
        let to_uv = |extractor: &Self, loop_nodes: &[usize]| -> Vec<[f64; 2]> {
            let mut uv: Vec<[f64; 2]> = Vec::with_capacity(loop_nodes.len());
            for &node in loop_nodes {
                let mut point = kind.uv_of(&placement, extractor.node_raw(node));
                if let (Some(period), Some(previous)) = (kind.u_period(), uv.last()) {
                    while point[0] - previous[0] > period / 2.0 {
                        point[0] -= period;
                    }
                    while previous[0] - point[0] > period / 2.0 {
                        point[0] += period;
                    }
                }
                uv.push(point);
            }
            uv
        };
        let outer_uv = to_uv(self, &outer);
        let signed_area = |uv: &[[f64; 2]]| -> f64 {
            let mut sum = 0.0;
            for i in 0..uv.len() {
                let p = uv[i];
                let q = uv[(i + 1) % uv.len()];
                sum += p[0] * q[1] - q[0] * p[1];
            }
            sum
        };
        let outer_sign = signed_area(&outer_uv).signum();

        // An axially straight cylindrical patch with paired arc samples
        // should connect corresponding rows. Ear clipping in UV can instead
        // span most of the circumference with a single interior chord.
        if matches!(kind, SurfaceKind::Cylindrical { .. })
            && holes.is_empty()
            && let Some(mut strips) = cylindrical_strips(&outer, &outer_uv)
        {
            if (outer_sign < 0.0) == same_sense {
                for triangle in &mut strips {
                    triangle.swap(1, 2);
                }
            }
            self.triangles.extend(strips);
            self.analytic_faces += 1;
            return Ok(());
        }

        // Combined node/UV arrays the ear clipper indexes into.
        let mut combined_nodes: Vec<usize> = outer.clone();
        let mut combined_uv: Vec<[f64; 2]> = outer_uv.clone();
        let mut polygon: Vec<usize> = (0..outer.len()).collect();
        for hole in &holes {
            let mut hole_uv = to_uv(self, hole);
            let mut hole_nodes: Vec<usize> = hole.clone();
            if signed_area(&hole_uv).signum() == outer_sign {
                hole_uv.reverse();
                hole_nodes.reverse();
            }
            // Bridge: hole vertex with max U to nearest visible
            // polygon vertex.
            let bridge_hole_local = (0..hole_uv.len())
                .max_by(|&a, &b| hole_uv[a][0].total_cmp(&hole_uv[b][0]))
                .unwrap_or(0);
            let hole_point = hole_uv[bridge_hole_local];
            let mut best: Option<(f64, usize)> = None;
            for (position, &poly_index) in polygon.iter().enumerate() {
                let candidate = combined_uv[poly_index];
                let dist =
                    (candidate[0] - hole_point[0]).powi(2) + (candidate[1] - hole_point[1]).powi(2);
                let crosses = (0..polygon.len()).any(|i| {
                    let a = combined_uv[polygon[i]];
                    let b = combined_uv[polygon[(i + 1) % polygon.len()]];
                    segments_cross(hole_point, candidate, a, b)
                });
                if !crosses && best.is_none_or(|(d, _)| dist < d) {
                    best = Some((dist, position));
                }
            }
            let Some((_, bridge_position)) = best else {
                return Err(CadImportError::UnsupportedStepGeometry(format!(
                    "ADVANCED_FACE #{face_id} has a hole that cannot be bridged for triangulation"
                )));
            };
            let base = combined_nodes.len();
            combined_nodes.extend_from_slice(&hole_nodes);
            combined_uv.extend_from_slice(&hole_uv);
            let bridge_vertex = polygon[bridge_position];
            // Splice: .. bridge, hole..., hole_start, bridge, rest..
            let mut merged: Vec<usize> = polygon[..=bridge_position].to_vec();
            for step in 0..hole_nodes.len() {
                merged.push(base + (bridge_hole_local + step) % hole_nodes.len());
            }
            merged.push(base + bridge_hole_local);
            merged.push(bridge_vertex);
            merged.extend_from_slice(&polygon[bridge_position + 1..]);
            polygon = merged;
        }

        // Ear-clip the (possibly bridged) polygon over combined UVs.
        // Duplicate bridge coordinates appear twice in the point list;
        // they are distinct slots with equal coordinates, which the
        // clipper accepts (only consecutive duplicates are rejected).
        let clip_points: Vec<[f64; 2]> = polygon.iter().map(|&i| combined_uv[i]).collect();
        let Some(local) = ear_clip_polygon(&clip_points) else {
            return Err(CadImportError::UnsupportedStepGeometry(format!(
                "ADVANCED_FACE #{face_id} boundary does not triangulate as one simple polygon"
            )));
        };
        for tri in local {
            let mut mapped = [
                combined_nodes[polygon[tri[0]]],
                combined_nodes[polygon[tri[1]]],
                combined_nodes[polygon[tri[2]]],
            ];
            if mapped[0] == mapped[1] || mapped[1] == mapped[2] || mapped[2] == mapped[0] {
                continue; // zero-area bridge residue
            }
            if !same_sense {
                mapped.swap(1, 2);
            }
            self.triangles.push(mapped);
        }
        self.analytic_faces += 1;
        Ok(())
    }

    fn triangulate_faceted_face(&mut self, face_id: usize) -> Result<(), CadImportError> {
        let face = self.file.get(face_id)?.clone();
        let params = face.primary_params();
        // FACE_SURFACE carries bounds at index 1, plain FACE too.
        let bounds = params.get(1).and_then(Param::as_list).ok_or_else(|| {
            CadImportError::InvalidGeometry("faceted FACE has no bounds list".to_owned())
        })?;
        let mut outer: Option<Vec<usize>> = None;
        let mut extra_bounds: Vec<Vec<usize>> = Vec::new();
        for bound_param in bounds {
            let bound_id = bound_param.as_ref_id().ok_or_else(|| {
                CadImportError::InvalidGeometry("face bound is not a reference".to_owned())
            })?;
            let is_outer = self.file.get(bound_id)?.has_type("FACE_OUTER_BOUND");
            let loop_nodes = self.loop_nodes(bound_id)?;
            if is_outer || outer.is_none() {
                if let Some(previous) = outer.replace(loop_nodes) {
                    extra_bounds.push(previous);
                }
            } else {
                extra_bounds.push(loop_nodes);
            }
        }
        let Some(outer) = outer else {
            return Err(CadImportError::InvalidGeometry(
                "faceted FACE has no outer bound".to_owned(),
            ));
        };
        if !extra_bounds.is_empty() {
            return Err(CadImportError::UnsupportedStepGeometry(
                "faceted FACE with inner bounds; export as ADVANCED_FACE".to_owned(),
            ));
        }
        let Some(fill) = triangulate_loop_3d(&self.nodes, &outer) else {
            return Err(CadImportError::UnsupportedStepGeometry(format!(
                "faceted FACE #{face_id} loop does not triangulate"
            )));
        };
        self.triangles.extend(fill);
        self.analytic_faces += 1;
        Ok(())
    }

    fn triangulate_shell(&mut self, shell_id: usize) -> Result<(), CadImportError> {
        let shell = self.file.get(shell_id)?.clone();
        let params = shell.primary_params();
        let faces = params
            .get(1)
            .and_then(Param::as_list)
            .ok_or_else(|| CadImportError::InvalidGeometry("shell has no face list".to_owned()))?;
        for face_param in faces {
            let face_id = face_param.as_ref_id().ok_or_else(|| {
                CadImportError::InvalidGeometry("shell face is not a reference".to_owned())
            })?;
            let face = self.file.get(face_id)?;
            if face.has_type("ADVANCED_FACE") {
                self.triangulate_advanced_face(face_id)?;
            } else if face.has_type("FACE_SURFACE") || face.has_type("FACE") {
                // FACE_SURFACE with an analytic surface behaves like
                // an advanced face; route by its surface parameter.
                if face
                    .primary_params()
                    .get(2)
                    .and_then(Param::as_ref_id)
                    .is_some()
                {
                    self.triangulate_advanced_face(face_id)?;
                } else {
                    self.triangulate_faceted_face(face_id)?;
                }
            } else {
                let kind = face
                    .parts
                    .first()
                    .map_or("?".to_owned(), |(name, _)| name.clone());
                return Err(CadImportError::UnsupportedStepGeometry(format!(
                    "shell face {kind} (#{face_id})"
                )));
            }
        }
        self.shells += 1;
        Ok(())
    }

    fn triangulate_tessellated_face(&mut self, face_id: usize) -> Result<(), CadImportError> {
        let face = self.file.get(face_id)?.clone();
        let params = face.primary_params().to_vec();
        // TRIANGULATED_FACE(name, coordinates, pnmax, normals, pnindex, triangles)
        let coords_id = self.param_ref(&params, 1, "TRIANGULATED_FACE coordinates")?;
        let coords_entity = self.file.get(coords_id)?.clone();
        let coord_params = coords_entity.primary_params();
        // Find the list-of-triples parameter leniently.
        let mut coordinate_list: Option<&[Param]> = None;
        for param in coord_params {
            if let Some(list) = param.as_list()
                && list
                    .first()
                    .and_then(Param::as_list)
                    .is_some_and(|triple| triple.len() == 3)
            {
                coordinate_list = Some(list);
                break;
            }
        }
        let Some(coordinate_list) = coordinate_list else {
            return Err(CadImportError::UnsupportedStepGeometry(
                "TRIANGULATED_FACE coordinates are not a CARTESIAN_POINT_LIST_3D".to_owned(),
            ));
        };
        let mut base_nodes = Vec::with_capacity(coordinate_list.len());
        for triple in coordinate_list {
            let values = triple.as_list().unwrap_or_default();
            if values.len() != 3 {
                return Err(CadImportError::InvalidGeometry(
                    "tessellated coordinate does not have 3 components".to_owned(),
                ));
            }
            let mut raw = [0.0; 3];
            for axis in 0..3 {
                raw[axis] = values[axis].as_f64().ok_or_else(|| {
                    CadImportError::InvalidGeometry(
                        "tessellated coordinate is not numeric".to_owned(),
                    )
                })?;
            }
            base_nodes.push(self.push_node(raw));
        }
        // pnindex (optional): maps triangle indices through an
        // intermediate index list.
        let pnindex: Vec<i64> = params
            .get(4)
            .and_then(Param::as_list)
            .map(|list| {
                list.iter()
                    .filter_map(|value| match value {
                        Param::Int(v) => Some(*v),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let triangles_param = params.get(5).and_then(Param::as_list).ok_or_else(|| {
            CadImportError::InvalidGeometry("TRIANGULATED_FACE has no triangle list".to_owned())
        })?;
        let resolve = |index: i64,
                       base_nodes: &[usize],
                       pnindex: &[i64]|
         -> Result<usize, CadImportError> {
            let direct = if pnindex.is_empty() {
                index
            } else {
                pnindex.get((index - 1) as usize).copied().ok_or_else(|| {
                    CadImportError::InvalidGeometry("tessellated pnindex out of range".to_owned())
                })?
            };
            base_nodes
                .get((direct - 1) as usize)
                .copied()
                .ok_or_else(|| {
                    CadImportError::InvalidGeometry(
                        "tessellated triangle index out of range".to_owned(),
                    )
                })
        };
        // Triangles arrive either as a flat index list or nested triples.
        let mut flat: Vec<i64> = Vec::new();
        for entry in triangles_param {
            match entry {
                Param::Int(value) => flat.push(*value),
                Param::List(triple) => {
                    for value in triple {
                        if let Param::Int(v) = value {
                            flat.push(*v);
                        }
                    }
                }
                _ => {}
            }
        }
        if !flat.len().is_multiple_of(3) {
            return Err(CadImportError::InvalidGeometry(
                "tessellated triangle indices are not a multiple of 3".to_owned(),
            ));
        }
        for triple in flat.chunks(3) {
            self.triangles.push([
                resolve(triple[0], &base_nodes, &pnindex)?,
                resolve(triple[1], &base_nodes, &pnindex)?,
                resolve(triple[2], &base_nodes, &pnindex)?,
            ]);
        }
        self.tessellated_faces += 1;
        Ok(())
    }
}

fn segments_cross(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    fn orient(p: [f64; 2], q: [f64; 2], r: [f64; 2]) -> f64 {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    }
    let d1 = orient(c, d, a);
    let d2 = orient(c, d, b);
    let d3 = orient(a, b, c);
    let d4 = orient(a, b, d);
    ((d1 > 0.0) != (d2 > 0.0))
        && ((d3 > 0.0) != (d4 > 0.0))
        && d1 != 0.0
        && d2 != 0.0
        && d3 != 0.0
        && d4 != 0.0
}

/// Resolves the file length scale (metres per unit) from global units.
fn file_length_scale(file: &StepFile) -> Result<f64, CadImportError> {
    fn unit_scale(file: &StepFile, unit_id: usize, depth: usize) -> Option<f64> {
        if depth > 4 {
            return None;
        }
        let entity = file.get(unit_id).ok()?;
        if !entity.has_type("LENGTH_UNIT") {
            return None;
        }
        if let Some(si) = entity.params("SI_UNIT") {
            // SI_UNIT(prefix?, name)
            let (prefix, name) = match si {
                [Param::Enum(prefix), Param::Enum(name)] => (Some(prefix.as_str()), name.as_str()),
                [Param::Null, Param::Enum(name)] => (None, name.as_str()),
                [Param::Enum(name)] => (None, name.as_str()),
                _ => return None,
            };
            if name != "METRE" {
                return None;
            }
            let factor = match prefix {
                None => 1.0,
                Some("KILO") => 1.0e3,
                Some("CENTI") => 1.0e-2,
                Some("MILLI") => 1.0e-3,
                Some("MICRO") => 1.0e-6,
                Some("NANO") => 1.0e-9,
                Some("DECI") => 1.0e-1,
                _ => return None,
            };
            return Some(factor);
        }
        if let Some(conversion) = entity.params("CONVERSION_BASED_UNIT") {
            // CONVERSION_BASED_UNIT(name, measure_with_unit)
            let measure_id = conversion.get(1)?.as_ref_id()?;
            let measure = file.get(measure_id).ok()?;
            let measure_params = measure.params("MEASURE_WITH_UNIT")?;
            let value = measure_params.first()?.as_f64()?;
            let base_id = measure_params.get(1)?.as_ref_id()?;
            let base = unit_scale(file, base_id, depth + 1)?;
            return Some(value * base);
        }
        None
    }

    for &context_id in file.ids_of_type("GLOBAL_UNIT_ASSIGNED_CONTEXT") {
        let entity = file.get(context_id)?;
        let Some(params) = entity.params("GLOBAL_UNIT_ASSIGNED_CONTEXT") else {
            continue;
        };
        let Some(units) = params.first().and_then(Param::as_list) else {
            continue;
        };
        for unit in units {
            if let Some(unit_id) = unit.as_ref_id()
                && let Some(scale) = unit_scale(file, unit_id, 0)
            {
                return Ok(scale);
            }
        }
    }
    Err(CadImportError::UnsupportedStepGeometry(
        "no resolvable length unit in the STEP global unit context".to_owned(),
    ))
}

/// Match both arc rows of a rectangular cylindrical patch in unwrapped UV.
fn cylindrical_strips(nodes: &[usize], uv: &[[f64; 2]]) -> Option<Vec<[usize; 3]>> {
    let low = uv.iter().map(|point| point[1]).min_by(f64::total_cmp)?;
    let high = uv.iter().map(|point| point[1]).max_by(f64::total_cmp)?;
    let z_tolerance = 64.0 * f64::EPSILON * high.abs().max(low.abs());
    if high - low <= 2.0 * z_tolerance {
        return None;
    }
    let mut rows = [Vec::new(), Vec::new()];
    for (index, &[u, z]) in uv.iter().enumerate() {
        if (z - low).abs() <= z_tolerance {
            rows[0].push((u, index));
        } else if (z - high).abs() <= z_tolerance {
            rows[1].push((u, index));
        } else {
            return None;
        }
    }
    let [bottom, top] = &mut rows;
    if bottom.len() < 2 || bottom.len() != top.len() {
        return None;
    }
    bottom.sort_by(|a, b| a.0.total_cmp(&b.0));
    top.sort_by(|a, b| a.0.total_cmp(&b.0));
    let adjacent = |a: usize, b: usize| a.abs_diff(b) == 1 || a.abs_diff(b) == uv.len() - 1;
    // Require original boundary adjacency so this path cannot discard
    // trim edges or reinterpret a nonrectangular loop as a rectangle.
    if !adjacent(bottom.first()?.1, top.first()?.1)
        || !adjacent(bottom.last()?.1, top.last()?.1)
        || bottom
            .iter()
            .zip(top.iter())
            .any(|(a, b)| (a.0 - b.0).abs() > 1e-12)
        || [bottom.as_slice(), top.as_slice()].iter().any(|row| {
            row.windows(2)
                .any(|pair| pair[0].0 >= pair[1].0 || !adjacent(pair[0].1, pair[1].1))
        })
    {
        return None;
    }
    let mut triangles = Vec::with_capacity(2 * (bottom.len() - 1));
    for (a, b) in bottom.windows(2).zip(top.windows(2)) {
        let [left, right] = [nodes[a[0].1], nodes[a[1].1]];
        let [upper_left, upper_right] = [nodes[b[0].1], nodes[b[1].1]];
        triangles.push([left, right, upper_right]);
        triangles.push([left, upper_right, upper_left]);
    }
    Some(triangles)
}

/// Parses STEP bytes into a triangulated surface in metres.
///
/// `caller_scale_m` must equal the scale declared by the file's
/// length unit; the check exists so units are never guessed or
/// double-applied.
///
/// # Errors
///
/// Returns [`CadImportError`] for malformed Part 21, a unit mismatch,
/// unsupported surfaces/curves/assemblies, or empty geometry.
pub fn parse_step(
    bytes: &[u8],
    caller_scale_m: f64,
) -> Result<(Vec<Point>, Vec<[usize; 3]>, StepReport), CadImportError> {
    parse_step_impl(bytes, caller_scale_m, None)
}

/// Import STEP with a circular-edge chord tolerance in metres.
///
/// The tolerance supplements the default ten-degree angular cap. Adjacent
/// faces still share the same samples for each circular edge.
///
/// # Errors
///
/// Returns an error if the tolerance is nonpositive or nonfinite, an edge
/// needs more than 720 segments, or STEP extraction fails.
pub fn parse_step_with_chord_tolerance(
    bytes: &[u8],
    caller_scale_m: f64,
    chord_tolerance_m: f64,
) -> Result<(Vec<Point>, Vec<[usize; 3]>, StepReport), CadImportError> {
    if !chord_tolerance_m.is_finite() || chord_tolerance_m <= 0.0 {
        return Err(CadImportError::InvalidGeometry(format!(
            "STEP chord tolerance must be finite and positive in metres, got {chord_tolerance_m}"
        )));
    }
    parse_step_impl(bytes, caller_scale_m, Some(chord_tolerance_m))
}

fn parse_step_impl(
    bytes: &[u8],
    caller_scale_m: f64,
    chord_tolerance_m: Option<f64>,
) -> Result<(Vec<Point>, Vec<[usize; 3]>, StepReport), CadImportError> {
    if !caller_scale_m.is_finite() || caller_scale_m <= 0.0 {
        return Err(CadImportError::InvalidUnitScale(caller_scale_m));
    }
    let file = parse_part21(bytes)?;
    if !file.ids_of_type("MAPPED_ITEM").is_empty() {
        return Err(CadImportError::UnsupportedStepGeometry(
            "assembly MAPPED_ITEM transforms; export the enclosure as a single solid".to_owned(),
        ));
    }
    let file_scale_m = file_length_scale(&file)?;
    let relative = (file_scale_m - caller_scale_m).abs() / file_scale_m.max(caller_scale_m);
    if relative > 1.0e-9 {
        return Err(CadImportError::StepUnitMismatch {
            file_scale_m,
            caller_scale_m,
        });
    }
    let mut extractor = Extractor {
        file: &file,
        chord_tolerance_m,
        scale: file_scale_m,
        nodes: Vec::new(),
        point_nodes: HashMap::new(),
        edge_samples: HashMap::new(),
        triangles: Vec::new(),
        shells: 0,
        tessellated_faces: 0,
        analytic_faces: 0,
    };
    for &shell_id in file.ids_of_type("CLOSED_SHELL") {
        extractor.triangulate_shell(shell_id)?;
    }
    for &shell_id in file.ids_of_type("OPEN_SHELL") {
        extractor.triangulate_shell(shell_id)?;
    }
    for &face_id in file.ids_of_type("TRIANGULATED_FACE") {
        extractor.triangulate_tessellated_face(face_id)?;
    }
    if extractor.triangles.is_empty() {
        return Err(CadImportError::UnsupportedStepGeometry(
            "no CLOSED_SHELL, OPEN_SHELL, or TRIANGULATED_FACE geometry found".to_owned(),
        ));
    }
    let report = StepReport {
        file_scale_m,
        entities: file.entities.len(),
        shells: extractor.shells,
        tessellated_faces: extractor.tessellated_faces,
        analytic_faces: extractor.analytic_faces,
    };
    Ok((extractor.nodes, extractor.triangles, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal Part 21 writer for fixtures: assigns sequential ids.
    pub(crate) struct Builder {
        next: usize,
        lines: Vec<String>,
    }

    impl Builder {
        pub(crate) fn new() -> Self {
            Self {
                next: 1,
                lines: Vec::new(),
            }
        }

        pub(crate) fn add(&mut self, body: String) -> usize {
            let id = self.next;
            self.next += 1;
            self.lines.push(format!("#{id} = {body};"));
            id
        }

        pub(crate) fn point(&mut self, x: f64, y: f64, z: f64) -> usize {
            self.add(format!("CARTESIAN_POINT('', ({x}, {y}, {z}))"))
        }

        pub(crate) fn direction(&mut self, x: f64, y: f64, z: f64) -> usize {
            self.add(format!("DIRECTION('', ({x}, {y}, {z}))"))
        }

        pub(crate) fn placement(
            &mut self,
            origin: [f64; 3],
            axis: [f64; 3],
            ref_dir: [f64; 3],
        ) -> usize {
            let origin = self.point(origin[0], origin[1], origin[2]);
            let axis = self.direction(axis[0], axis[1], axis[2]);
            let ref_dir = self.direction(ref_dir[0], ref_dir[1], ref_dir[2]);
            self.add(format!(
                "AXIS2_PLACEMENT_3D('', #{origin}, #{axis}, #{ref_dir})"
            ))
        }

        pub(crate) fn vertex(&mut self, point: usize) -> usize {
            self.add(format!("VERTEX_POINT('', #{point})"))
        }

        pub(crate) fn line_edge(
            &mut self,
            start: usize,
            end: usize,
            start_point: [f64; 3],
            direction: [f64; 3],
        ) -> usize {
            let pnt = self.point(start_point[0], start_point[1], start_point[2]);
            let dir = self.direction(direction[0], direction[1], direction[2]);
            let vector = self.add(format!("VECTOR('', #{dir}, 1.0)"));
            let line = self.add(format!("LINE('', #{pnt}, #{vector})"));
            self.add(format!("EDGE_CURVE('', #{start}, #{end}, #{line}, .T.)"))
        }

        pub(crate) fn oriented(&mut self, edge: usize, forward: bool) -> usize {
            let flag = if forward { ".T." } else { ".F." };
            self.add(format!("ORIENTED_EDGE('', *, *, #{edge}, {flag})"))
        }

        pub(crate) fn edge_loop(&mut self, oriented: &[usize]) -> usize {
            let list = oriented
                .iter()
                .map(|id| format!("#{id}"))
                .collect::<Vec<_>>()
                .join(", ");
            self.add(format!("EDGE_LOOP('', ({list}))"))
        }

        pub(crate) fn outer_bound(&mut self, loop_id: usize) -> usize {
            self.add(format!("FACE_OUTER_BOUND('', #{loop_id}, .T.)"))
        }

        pub(crate) fn inner_bound(&mut self, loop_id: usize) -> usize {
            self.add(format!("FACE_BOUND('', #{loop_id}, .T.)"))
        }

        pub(crate) fn plane_face(&mut self, bounds: &[usize], placement: usize) -> usize {
            let plane = self.add(format!("PLANE('', #{placement})"));
            let list = bounds
                .iter()
                .map(|id| format!("#{id}"))
                .collect::<Vec<_>>()
                .join(", ");
            self.add(format!("ADVANCED_FACE('', ({list}), #{plane}, .T.)"))
        }

        pub(crate) fn finish(mut self, extra: &[String]) -> Vec<u8> {
            // Length unit: millimetres, declared through the global
            // unit-assigned context like real CAD exports.
            let length_unit =
                self.add("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI., .METRE.) )".to_owned());
            let angle_unit =
                self.add("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($, .RADIAN.) )".to_owned());
            let solid_unit =
                self.add("( NAMED_UNIT(*) SI_UNIT($, .STERADIAN.) SOLID_ANGLE_UNIT() )".to_owned());
            self.add(format!(
                "( GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{length_unit})) GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length_unit}, #{angle_unit}, #{solid_unit})) REPRESENTATION_CONTEXT('', '') )"
            ));
            let mut out = String::from(
                "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION(('fixture'), '2;1');\nFILE_NAME('fixture', '2026-10-31', (''), (''), '', '', '');\nFILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n",
            );
            for line in &self.lines {
                out.push_str(line);
                out.push('\n');
            }
            for line in extra {
                out.push_str(line);
                out.push('\n');
            }
            out.push_str("ENDSEC;\nEND-ISO-10303-21;\n");
            out.into_bytes()
        }
    }

    /// Box [0,1000]^2 x [0,500] mm as six planar ADVANCED_FACEs.
    pub(crate) fn box_step() -> Vec<u8> {
        let mut b = Builder::new();
        // Corner points (x, y, z), z-up box.
        let corners: [[f64; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [1000.0, 0.0, 0.0],
            [1000.0, 1000.0, 0.0],
            [0.0, 1000.0, 0.0],
            [0.0, 0.0, 500.0],
            [1000.0, 0.0, 500.0],
            [1000.0, 1000.0, 500.0],
            [0.0, 1000.0, 500.0],
        ];
        let points: Vec<usize> = corners.iter().map(|c| b.point(c[0], c[1], c[2])).collect();
        let vertices: Vec<usize> = points.iter().map(|&p| b.vertex(p)).collect();
        // Undirected edges between corner indices.
        let edge_defs: [(usize, usize); 12] = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        ];
        let mut edges: std::collections::HashMap<(usize, usize), usize> =
            std::collections::HashMap::new();
        for &(i, j) in &edge_defs {
            let dir = [
                corners[j][0] - corners[i][0],
                corners[j][1] - corners[i][1],
                corners[j][2] - corners[i][2],
            ];
            let edge = b.line_edge(vertices[i], vertices[j], corners[i], dir);
            edges.insert((i, j), edge);
        }
        let loop_from = |b: &mut Builder, ring: &[usize]| -> usize {
            let mut oriented = Vec::new();
            for k in 0..ring.len() {
                let (i, j) = (ring[k], ring[(k + 1) % ring.len()]);
                if let Some(&edge) = edges.get(&(i, j)) {
                    oriented.push(b.oriented(edge, true));
                } else {
                    let edge = edges[&(j, i)];
                    oriented.push(b.oriented(edge, false));
                }
            }
            b.edge_loop(&oriented)
        };
        // Outward-oriented faces (ring order as seen from outside).
        let face_defs: [(&[usize], [f64; 3], [f64; 3], [f64; 3]); 6] = [
            (&[0, 3, 2, 1], [0.0; 3], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]), // bottom
            (
                &[4, 5, 6, 7],
                [0.0, 0.0, 500.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
            ), // top
            (&[0, 1, 5, 4], [0.0; 3], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]), // front y=0
            (
                &[2, 3, 7, 6],
                [0.0, 1000.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
            ), // back
            (&[0, 4, 7, 3], [0.0; 3], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), // left x=0
            (
                &[1, 2, 6, 5],
                [1000.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
            ), // right
        ];
        let mut faces = Vec::new();
        for (ring, origin, axis, ref_dir) in face_defs {
            let loop_id = loop_from(&mut b, ring);
            let bound = b.outer_bound(loop_id);
            let placement = b.placement(origin, axis, ref_dir);
            faces.push(b.plane_face(&[bound], placement));
        }
        let face_list = faces
            .iter()
            .map(|id| format!("#{id}"))
            .collect::<Vec<_>>()
            .join(", ");
        let shell = b.add(format!("CLOSED_SHELL('', ({face_list}))"));
        b.add(format!("MANIFOLD_SOLID_BREP('box', #{shell})"));
        b.finish(&[])
    }

    pub(crate) fn signed_volume(nodes: &[Point], triangles: &[[usize; 3]]) -> f64 {
        let mut volume6 = 0.0;
        for tri in triangles {
            let a = nodes[tri[0]];
            let b = nodes[tri[1]];
            let c = nodes[tri[2]];
            volume6 += a.x * (b.y * c.z - b.z * c.y)
                + a.y * (b.z * c.x - b.x * c.z)
                + a.z * (b.x * c.y - b.y * c.x);
        }
        volume6 / 6.0
    }

    #[test]
    fn planar_brep_box_imports_with_mm_units() {
        let bytes = box_step();
        let (nodes, triangles, report) = parse_step(&bytes, 0.001).expect("box STEP parses");
        assert_eq!(report.shells, 1);
        assert_eq!(report.analytic_faces, 6);
        assert_eq!(triangles.len(), 12);
        let volume = signed_volume(&nodes, &triangles);
        assert!(
            (volume - 0.5).abs() < 1e-9,
            "volume {volume} (1x1x0.5 m box)"
        );
    }

    #[test]
    fn unit_mismatch_fails_closed() {
        let bytes = box_step();
        assert!(matches!(
            parse_step(&bytes, 1.0),
            Err(CadImportError::StepUnitMismatch { .. })
        ));
    }

    #[test]
    fn plate_with_circular_hole_triangulates_around_hole() {
        let mut b = Builder::new();
        // Rectangle 200x100 mm in z=0 plane.
        let corners: [[f64; 3]; 4] = [
            [0.0, 0.0, 0.0],
            [200.0, 0.0, 0.0],
            [200.0, 100.0, 0.0],
            [0.0, 100.0, 0.0],
        ];
        let points: Vec<usize> = corners.iter().map(|c| b.point(c[0], c[1], c[2])).collect();
        let vertices: Vec<usize> = points.iter().map(|&p| b.vertex(p)).collect();
        let mut oriented = Vec::new();
        for k in 0..4 {
            let (i, j) = (k, (k + 1) % 4);
            let dir = [
                corners[j][0] - corners[i][0],
                corners[j][1] - corners[i][1],
                0.0,
            ];
            let edge = b.line_edge(vertices[i], vertices[j], corners[i], dir);
            oriented.push(b.oriented(edge, true));
        }
        let outer_loop = b.edge_loop(&oriented);
        let outer = b.outer_bound(outer_loop);
        // Full-circle hole: centre (100, 50), radius 25.
        let on_circle = b.point(125.0, 50.0, 0.0);
        let circle_vertex = b.vertex(on_circle);
        let circle_placement = b.placement([100.0, 50.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let circle = b.add(format!("CIRCLE('', #{circle_placement}, 25.0)"));
        let circle_edge = b.add(format!(
            "EDGE_CURVE('', #{circle_vertex}, #{circle_vertex}, #{circle}, .T.)"
        ));
        // Inner bounds traverse clockwise seen from +z.
        let inner_oriented = b.oriented(circle_edge, false);
        let inner_loop = b.edge_loop(&[inner_oriented]);
        let inner = b.inner_bound(inner_loop);
        let placement = b.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let face = b.plane_face(&[outer, inner], placement);
        let shell = b.add(format!("OPEN_SHELL('', (#{face}))"));
        b.add(format!("SHELL_BASED_SURFACE_MODEL('', (#{shell}))"));
        let bytes = b.finish(&[]);

        let (nodes, triangles, _report) = parse_step(&bytes, 0.001).expect("plate STEP parses");
        assert!(!triangles.is_empty());
        let mut area = 0.0;
        for tri in &triangles {
            let centroid = [
                (nodes[tri[0]].x + nodes[tri[1]].x + nodes[tri[2]].x) / 3.0,
                (nodes[tri[0]].y + nodes[tri[1]].y + nodes[tri[2]].y) / 3.0,
            ];
            let r = ((centroid[0] - 0.1).powi(2) + (centroid[1] - 0.05).powi(2)).sqrt();
            assert!(r > 0.020, "triangle centroid inside the hole (r={r})");
            let (a1, a2, a3) = (nodes[tri[0]], nodes[tri[1]], nodes[tri[2]]);
            let ux = [a2.x - a1.x, a2.y - a1.y, a2.z - a1.z];
            let vx = [a3.x - a1.x, a3.y - a1.y, a3.z - a1.z];
            area += 0.5
                * (ux[1] * vx[2] - ux[2] * vx[1])
                    .hypot((ux[2] * vx[0] - ux[0] * vx[2]).hypot(ux[0] * vx[1] - ux[1] * vx[0]));
        }
        let expected = 0.2 * 0.1 - std::f64::consts::PI * 0.025 * 0.025;
        assert!(
            (area - expected).abs() < 0.02 * expected,
            "plate area {area} vs analytic {expected}"
        );
    }

    #[test]
    fn tessellated_face_imports() {
        let mut b = Builder::new();
        let coords = b.add(
            "CARTESIAN_POINT_LIST_3D('', 4, ((0.0, 0.0, 0.0), (1000.0, 0.0, 0.0), \
             (1000.0, 1000.0, 0.0), (0.0, 1000.0, 0.0)))"
                .to_owned(),
        );
        b.add(format!(
            "TRIANGULATED_FACE('', #{coords}, 4, ((0.0, 0.0, 1.0)), (), ((1, 2, 3), (1, 3, 4)))"
        ));
        let bytes = b.finish(&[]);
        let (nodes, triangles, report) = parse_step(&bytes, 0.001).expect("tessellated parses");
        assert_eq!(report.tessellated_faces, 1);
        assert_eq!(nodes.len(), 4);
        assert_eq!(triangles.len(), 2);
    }

    #[test]
    fn unsupported_surface_fails_closed() {
        let mut b = Builder::new();
        let placement = b.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let surface = b.add(format!(
            "B_SPLINE_SURFACE_WITH_KNOTS('', 1, 1, ((#{placement})), .UNSPECIFIED., .F., .F., .F., (2), (2), (0.0, 1.0), (0.0, 1.0), .UNSPECIFIED.)"
        ));
        let p = b.point(0.0, 0.0, 0.0);
        let v = b.vertex(p);
        let edge = b.line_edge(v, v, [0.0; 3], [1.0, 0.0, 0.0]);
        let oriented = b.oriented(edge, true);
        let loop_id = b.edge_loop(&[oriented]);
        let bound = b.outer_bound(loop_id);
        let face = b.add(format!("ADVANCED_FACE('', (#{bound}), #{surface}, .T.)"));
        b.add(format!("CLOSED_SHELL('', (#{face}))"));
        let bytes = b.finish(&[]);
        assert!(matches!(
            parse_step(&bytes, 0.001),
            Err(CadImportError::UnsupportedStepGeometry(_))
        ));
    }
}

#[cfg(test)]
mod extra_tests {
    use super::tests::{Builder, box_step, signed_volume};
    use super::*;
    use crate::mesh::cad_import::{DefeatureOp, RepairOptions, import_surface_with_repair};

    #[test]
    fn step_box_flows_through_repair_pipeline() {
        let bytes = box_step();
        let options = RepairOptions {
            fill_holes: true,
            require_watertight: true,
            ..RepairOptions::default()
        };
        let surface =
            import_surface_with_repair(&bytes, "box", 0.001, &options, DefeatureOp::Flag, 0.0)
                .expect("STEP box imports through cad_import");
        assert!(surface.report.is_watertight());
        let volume = surface.report.repair.signed_volume_m3.expect("volume");
        assert!((volume - 0.5).abs() < 1e-9, "volume {volume}");
        assert!(signed_volume(&surface.nodes, &surface.triangles) > 0.0);
    }

    fn half_cylinder_step(closed: bool) -> Vec<u8> {
        let mut b = Builder::new();
        // Half cylinder: radius 50 mm, height 100 mm, axis +z through
        // the origin, spanning angles 0..180 degrees (y >= 0 side).
        let p_a = b.point(50.0, 0.0, 0.0);
        let p_b = b.point(-50.0, 0.0, 0.0);
        let p_c = b.point(-50.0, 0.0, 100.0);
        let p_d = b.point(50.0, 0.0, 100.0);
        let v_a = b.vertex(p_a);
        let v_b = b.vertex(p_b);
        let v_c = b.vertex(p_c);
        let v_d = b.vertex(p_d);
        let placement_bottom = b.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let placement_top = b.placement([0.0, 0.0, 100.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let circle_bottom = b.add(format!("CIRCLE('', #{placement_bottom}, 50.0)"));
        let arc_bottom = b.add(format!(
            "EDGE_CURVE('', #{v_a}, #{v_b}, #{circle_bottom}, .T.)"
        ));
        let circle_top = b.add(format!("CIRCLE('', #{placement_top}, 50.0)"));
        let arc_top = b.add(format!(
            "EDGE_CURVE('', #{v_d}, #{v_c}, #{circle_top}, .T.)"
        ));
        let line_up_b = b.line_edge(v_b, v_c, [-50.0, 0.0, 0.0], [0.0, 0.0, 1.0]);
        let line_down_d = b.line_edge(v_d, v_a, [50.0, 0.0, 100.0], [0.0, 0.0, -1.0]);
        let o1 = b.oriented(arc_bottom, true);
        let o2 = b.oriented(line_up_b, true);
        // Top arc runs c->d in the loop; its edge is stored d->c with
        // a point-order opposite to the CCW parametrization... keep
        // the loop as a->b->c->d->a using the stored directions:
        let o3 = b.oriented(arc_top, false);
        let o4 = b.oriented(line_down_d, true);
        let loop_id = b.edge_loop(&[o1, o2, o3, o4]);
        let bound = b.outer_bound(loop_id);
        let cyl_placement = b.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
        let surface = b.add(format!("CYLINDRICAL_SURFACE('', #{cyl_placement}, 50.0)"));
        let face = b.add(format!("ADVANCED_FACE('', (#{bound}), #{surface}, .T.)"));
        if closed {
            let bottom_diameter = b.line_edge(v_a, v_b, [50.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
            let top_diameter = b.line_edge(v_c, v_d, [-50.0, 0.0, 100.0], [1.0, 0.0, 0.0]);
            let bottom_arc_edge = b.oriented(arc_bottom, false);
            let bottom_edge = b.oriented(bottom_diameter, true);
            let bottom_loop = b.edge_loop(&[bottom_arc_edge, bottom_edge]);
            let bottom_bound = b.outer_bound(bottom_loop);
            let bottom_placement = b.placement([0.0; 3], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]);
            let bottom_plane = b.add(format!("PLANE('', #{bottom_placement})"));
            let bottom_face = b.add(format!(
                "ADVANCED_FACE('', (#{bottom_bound}), #{bottom_plane}, .T.)"
            ));

            let top_arc_edge = b.oriented(arc_top, true);
            let top_edge = b.oriented(top_diameter, true);
            let top_loop = b.edge_loop(&[top_arc_edge, top_edge]);
            let top_bound = b.outer_bound(top_loop);
            let top_plane = b.add(format!("PLANE('', #{placement_top})"));
            let top_face = b.add(format!(
                "ADVANCED_FACE('', (#{top_bound}), #{top_plane}, .T.)"
            ));

            let flat_edges = [
                b.oriented(bottom_diameter, false),
                b.oriented(line_down_d, false),
                b.oriented(top_diameter, false),
                b.oriented(line_up_b, false),
            ];
            let flat_loop = b.edge_loop(&flat_edges);
            let flat_bound = b.outer_bound(flat_loop);
            let flat_placement = b.placement([0.0; 3], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]);
            let flat_plane = b.add(format!("PLANE('', #{flat_placement})"));
            let flat_face = b.add(format!(
                "ADVANCED_FACE('', (#{flat_bound}), #{flat_plane}, .T.)"
            ));
            b.add(format!(
                "CLOSED_SHELL('', (#{face}, #{bottom_face}, #{top_face}, #{flat_face}))"
            ));
        } else {
            b.add(format!("OPEN_SHELL('', (#{face}))"));
        }
        b.finish(&[])
    }

    #[test]
    fn cylindrical_half_shell_imports_on_radius() {
        let bytes = half_cylinder_step(false);
        let (default_nodes, _, _) = parse_step(&bytes, 0.001).expect("default cylinder");
        let tolerance = 1e-5;
        let (nodes, triangles, report) =
            parse_step_with_chord_tolerance(&bytes, 0.001, tolerance).expect("refined cylinder");
        assert!(nodes.len() > default_nodes.len());
        assert_eq!(report.analytic_faces, 1);
        assert!(!triangles.is_empty());
        for node in &nodes {
            let radius = (node.x * node.x + node.y * node.y).sqrt();
            assert!(
                (radius - 0.05).abs() < 1e-9,
                "node at radius {radius}, expected 0.05 m"
            );
            assert!(node.y >= -1e-12, "half shell stays at y >= 0");
        }
        // Top and bottom chords must honor the radial tolerance. The area
        // also approaches that of the analytic half cylinder.
        let mut area = 0.0;
        for &[a, b, c] in &triangles {
            let [a, b, c] = [nodes[a], nodes[b], nodes[c]];
            let ab = [b.x - a.x, b.y - a.y, b.z - a.z];
            let ac = [c.x - a.x, c.y - a.y, c.z - a.z];
            let cross = [
                ab[1] * ac[2] - ab[2] * ac[1],
                ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0],
            ];
            area += 0.5
                * cross
                    .iter()
                    .map(|component| component * component)
                    .sum::<f64>()
                    .sqrt();
            for (left, right) in [(a, b), (b, c), (c, a)] {
                if left.z == right.z {
                    let mid_radius = (0.5 * (left.x + right.x)).hypot(0.5 * (left.y + right.y));
                    assert!(0.05 - mid_radius <= tolerance + 1e-12);
                }
            }
        }
        let exact_area = std::f64::consts::PI * 0.05 * 0.1;
        assert!(
            (area / exact_area - 1.0).abs() < 1e-4,
            "side area {area}, exact {exact_area}"
        );
        assert!(matches!(
            parse_step_with_chord_tolerance(&bytes, 0.001, 1e-12),
            Err(CadImportError::UnsupportedStepGeometry(_))
        ));
        assert!(matches!(
            parse_step_with_chord_tolerance(&bytes, 0.001, 0.0),
            Err(CadImportError::InvalidGeometry(_))
        ));
    }

    #[test]
    fn sampled_halves_and_caps_share_edges_and_keep_positive_volume() {
        use crate::mesh::cad_import::repair_surface;

        let bytes = half_cylinder_step(true);
        let (nodes, triangles, report) =
            parse_step_with_chord_tolerance(&bytes, 0.001, 1e-5).expect("closed STEP cylinder");
        assert_eq!(report.analytic_faces, 4);
        let exact = std::f64::consts::PI * 0.05_f64.powi(2) * 0.1 / 2.0;
        let before = signed_volume(&nodes, &triangles);
        assert!(
            (before / exact - 1.0).abs() < 3e-4,
            "signed volume {before}"
        );
        let repaired = repair_surface(
            nodes,
            triangles,
            &RepairOptions {
                require_watertight: true,
                detect_self_intersections: true,
                ..RepairOptions::default()
            },
        )
        .expect("shared edge samples close without repair");
        assert!((repaired.report.signed_volume_m3.unwrap() - before).abs() < 1e-15);
    }
}

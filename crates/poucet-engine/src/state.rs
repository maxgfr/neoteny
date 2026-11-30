//! `store.pbs`, format PBS1 (SPEC §8.3; byte layout in docs/STORE.md).
//!
//! ```text
//! header : "PBS1" | u32 version | u8[32] base_sha256 | u32 habit_night | u64 birth_unix | u32 day
//!          | u64 next_id | u32 n_pebbles | u16 ring_head | u16 ring_count | f32 ring[512]
//! record : 72-byte fixed part, then cue u16[n_cue], span u16[n_span], addr i8[dim],
//!          keys i8[n_span*dim], then n_returns × { u32 day | f32 relief | u8 origin | u8 n_cue
//!          | u8 n_tok | u8 pad | u16 toks[n_cue + n_tok] }
//! trailer: u32 crc32 of all preceding bytes
//! ```
//!
//! Everything is little-endian and packed. Pebbles are written in increasing id order.

use crate::config::{Origin, Status, RING};
use crate::hash::crc32;
use crate::store::{Pebble, Return, Store};
use crate::{Error, Result};

pub const MAGIC: &[u8; 4] = b"PBS1";
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 4 + 4 + 32 + 4 + 8 + 4 + 8 + 4 + 2 + 2 + 4 * RING;
pub const RECORD_FIXED_BYTES: usize = 72;

struct W(Vec<u8>);

impl W {
    fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn i8s(&mut self, v: &[i8]) {
        self.0.extend(v.iter().map(|&x| x as u8));
    }
    fn u16s(&mut self, v: &[u16]) {
        for &x in v {
            self.u16(x);
        }
    }
}

/// Serialise the store.
pub fn write(store: &Store) -> Vec<u8> {
    let dim = store.dim();
    let mut w = W(Vec::with_capacity(
        HEADER_BYTES + store.pebbles.len() * 4096,
    ));
    w.0.extend_from_slice(MAGIC);
    w.u32(VERSION);
    w.0.extend_from_slice(&store.base_sha256);
    w.u32(store.habit_night);
    w.u64(store.birth_unix);
    w.u32(store.day);
    w.u64(store.next_id);
    w.u32(store.pebbles.len() as u32);
    w.u16(store.ring_head);
    w.u16(store.ring_count);
    for &g in &store.ring {
        w.f32(g);
    }
    debug_assert_eq!(w.0.len(), HEADER_BYTES);
    for p in &store.pebbles {
        let start = w.0.len();
        w.u64(p.id);
        w.u64(p.created_unix);
        w.u32(p.day);
        w.u8(p.origin as u8);
        w.u8(p.status as u8);
        w.u16(p.flags);
        w.u8(p.cue.len() as u8);
        w.u8(p.span.len() as u8);
        w.u8(p.returns.len() as u8);
        w.u8(0);
        w.f32(p.e);
        w.u16(p.r);
        w.u16(p.h);
        w.u16(p.r_parent);
        w.u16(0);
        w.u32(p.hits);
        w.u32(p.recur);
        w.u16(p.succ);
        w.u16(p.idle);
        w.f32(p.g);
        w.u64(p.supersedes);
        w.u32(p.last_hit_day);
        w.u32(p.folded_night);
        debug_assert_eq!(w.0.len() - start, RECORD_FIXED_BYTES);
        w.u16s(&p.cue);
        w.u16s(&p.span);
        debug_assert_eq!(p.addr.len(), dim);
        debug_assert_eq!(p.keys.len(), p.span.len() * dim);
        w.i8s(&p.addr);
        w.i8s(&p.keys);
        for r in &p.returns {
            w.u32(r.day);
            w.f32(r.relief);
            w.u8(r.origin as u8);
            w.u8(r.cue.len() as u8);
            w.u8(r.toks.len() as u8);
            w.u8(0);
            w.u16s(&r.cue);
            w.u16s(&r.toks);
        }
    }
    let crc = crc32(&w.0);
    w.u32(crc);
    w.0
}

struct R<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|&e| e <= self.b.len());
        let end = end.ok_or_else(|| Error::Format("PBS1: unexpected end of data".into()))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i8s(&mut self, n: usize) -> Result<Vec<i8>> {
        Ok(self.take(n)?.iter().map(|&x| x as i8).collect())
    }
    fn u16s(&mut self, n: usize) -> Result<Vec<u16>> {
        Ok(self
            .take(2 * n)?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }
}

/// Check the trailer CRC of a PBS1 file without parsing it.
pub fn crc_ok(bytes: &[u8]) -> bool {
    if bytes.len() < 4 {
        return false;
    }
    let (body, tail) = bytes.split_at(bytes.len() - 4);
    crc32(body) == u32::from_le_bytes(tail.try_into().unwrap())
}

/// Parse a PBS1 file whose keys have `dim` int8 entries.
pub fn read(bytes: &[u8], dim: usize) -> Result<Store> {
    if bytes.len() < HEADER_BYTES + 4 {
        return Err(Error::Format("PBS1: file too short".into()));
    }
    if !crc_ok(bytes) {
        return Err(Error::Format("PBS1: CRC mismatch".into()));
    }
    let body = &bytes[..bytes.len() - 4];
    let mut r = R { b: body, pos: 0 };
    if r.take(4)? != MAGIC {
        return Err(Error::Format("PBS1: bad magic".into()));
    }
    let version = r.u32()?;
    if version != VERSION {
        return Err(Error::Format(format!(
            "PBS1: version {version} is not supported"
        )));
    }
    let mut sha = [0u8; 32];
    sha.copy_from_slice(r.take(32)?);
    let mut s = Store::new(sha, dim);
    s.habit_night = r.u32()?;
    s.birth_unix = r.u64()?;
    s.day = r.u32()?;
    s.next_id = r.u64()?;
    let n = r.u32()? as usize;
    s.ring_head = r.u16()?;
    s.ring_count = r.u16()?;
    if s.ring_head as usize >= RING || s.ring_count as usize > RING {
        return Err(Error::Format("PBS1: ring index out of range".into()));
    }
    for g in s.ring.iter_mut() {
        *g = r.f32()?;
    }
    let mut last_id = 0u64;
    for _ in 0..n {
        let id = r.u64()?;
        if id <= last_id || id >= s.next_id {
            return Err(Error::Format(format!("PBS1: pebble id {id} out of order")));
        }
        last_id = id;
        let created_unix = r.u64()?;
        let day = r.u32()?;
        let origin = Origin::from_u8(r.u8()?)?;
        let status = Status::from_u8(r.u8()?)?;
        let flags = r.u16()?;
        let n_cue = r.u8()? as usize;
        let n_span = r.u8()? as usize;
        let n_ret = r.u8()? as usize;
        r.u8()?;
        let e = r.f32()?;
        let rr = r.u16()?;
        let h = r.u16()?;
        let r_parent = r.u16()?;
        r.u16()?;
        let hits = r.u32()?;
        let recur = r.u32()?;
        let succ = r.u16()?;
        let idle = r.u16()?;
        let g = r.f32()?;
        let supersedes = r.u64()?;
        let last_hit_day = r.u32()?;
        let folded_night = r.u32()?;
        let cue = r.u16s(n_cue)?;
        let span = r.u16s(n_span)?;
        if span.is_empty() {
            return Err(Error::Format(format!(
                "PBS1: pebble {id} has an empty span"
            )));
        }
        let addr = r.i8s(dim)?;
        let keys = r.i8s(n_span * dim)?;
        let mut returns = Vec::with_capacity(n_ret);
        for _ in 0..n_ret {
            let rday = r.u32()?;
            let relief = r.f32()?;
            let rorigin = Origin::from_u8(r.u8()?)?;
            let nc = r.u8()? as usize;
            let nt = r.u8()? as usize;
            r.u8()?;
            returns.push(Return {
                day: rday,
                relief,
                origin: rorigin,
                cue: r.u16s(nc)?,
                toks: r.u16s(nt)?,
            });
        }
        s.pebbles.push(Pebble {
            id,
            created_unix,
            day,
            origin,
            status,
            flags,
            cue,
            span,
            addr,
            keys,
            e,
            r: rr,
            h,
            r_parent,
            hits,
            recur,
            succ,
            idle,
            g,
            supersedes,
            last_hit_day,
            folded_night,
            returns,
        });
    }
    if r.pos != body.len() {
        return Err(Error::Format(
            "PBS1: trailing bytes after the last record".into(),
        ));
    }
    s.touch();
    Ok(s)
}

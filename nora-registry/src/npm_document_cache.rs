// Copyright (c) 2026 The NORA Authors
// SPDX-License-Identifier: MIT

//! Served npm metadata documents, kept in memory and shared by every request for them.
//!
//! A cache hit on a packument used to read the stored copy, hash it, parse it twice and, for
//! `application/vnd.npm.install-v1+json`, build the abbreviated document: each request held
//! its own copies, so memory grew with the requests in flight. A CI fleet installing the same
//! lockfile at once held one set of copies per job.
//!
//! This cache keeps the finished body, once per storage key and form. An entry is valid only
//! while the key's fingerprint (`storage::Storage::fingerprint`) matches the one recorded with
//! the entry. The fingerprint is the hash pin plus metadata the backend reads without the
//! bytes: the file's inode, ctime and size on the local backend, and the ETag on S3 and GCS.
//! Every write through NORA changes the pin. A write outside NORA, such as one from another
//! instance, an edit or a restore, changes the metadata. Either way the fingerprint changes,
//! so no writer has to remember to evict. Reading a fingerprint takes a map lookup and a
//! `stat` on the local backend, and a HEAD request on S3. The cache skips objects without a
//! pin (written before pins) and objects on stores that send no ETag.
//!
//! The cache holds at most `budget` bytes of bodies and drops the least recently used first.
//! A body larger than an eighth of the budget is not kept, so one huge packument cannot push
//! out the many small ones a lockfile names.
//!
//! A hit does not read the stored object, so it does not hash it again. This is a narrow
//! exception to the read-path invariant in `storage::Storage::get_pinned` (#582): what a hit
//! sends was built from bytes verified when they were read, and is held only in memory.
//! Damage below the filesystem, such as bit rot, doesn't change the fingerprint. The cache
//! keeps serving the old body until the copy's TTL passes and NORA reads and verifies the copy
//! again. Internal packages, whose copies never pass their TTL, are not cached.
//!
//! The body is built where it always was, on the request that read the copy; the cache only
//! keeps it. Requests that miss at the same moment wait on the first one through `flights`
//! and serve its answer (`registry::npm::upstream_metadata`).

use crate::proxy_coalesce::InflightMap;
use axum::body::Bytes;
use lru::LruCache;
use parking_lot::Mutex;

/// The default budget. A CI fleet installing a few large lockfiles filled 256 MiB within a
/// minute.
pub(crate) const DEFAULT_BUDGET_BYTES: usize = 512 * 1024 * 1024;

/// Which form of a document a request is answered with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Form {
    Full,
    /// The `application/vnd.npm.install-v1+json` projection of a packument.
    Abbreviated,
}

/// A response body ready to send, and its `Content-Type`.
#[derive(Clone, Debug)]
pub(crate) struct Served {
    pub(crate) body: Bytes,
    pub(crate) content_type: &'static str,
}

/// What a miss in flight hands the requests waiting on it.
#[derive(Clone, Debug)]
pub(crate) enum Shared {
    /// A fresh metadata answer, which every waiter serves.
    Served(Served),
    /// The upstream sent NORA somewhere it doesn't reach. Every waiter answers 502, as the
    /// revalidation single-flight does, instead of asking the upstream again.
    Refused,
}

struct Entry {
    fingerprint: String,
    served: Served,
}

struct Entries {
    map: LruCache<(String, Form), Entry>,
    bytes: usize,
}

/// See the module documentation.
pub(crate) struct DocumentCache {
    entries: Mutex<Entries>,
    budget: usize,
    /// Misses in flight, by storage key and form: concurrent misses run the read path once.
    pub(crate) flights: InflightMap<Shared>,
}

impl DocumentCache {
    pub(crate) fn new(budget: usize) -> Self {
        DocumentCache {
            entries: Mutex::new(Entries {
                map: LruCache::unbounded(),
                bytes: 0,
            }),
            budget,
            flights: InflightMap::new(),
        }
    }

    /// The body kept for `key` in `form`, when it was built from the bytes `fingerprint` names. An
    /// entry built from other bytes is dropped.
    pub(crate) fn get(&self, key: &str, form: Form, fingerprint: &str) -> Option<Served> {
        let mut entries = self.entries.lock();
        let map_key = (key.to_string(), form);
        match entries.map.get(&map_key) {
            Some(entry) if entry.fingerprint == fingerprint => return Some(entry.served.clone()),
            Some(_) => {}
            None => return None,
        }
        if let Some(stale) = entries.map.pop(&map_key) {
            entries.bytes -= stale.served.body.len();
            set_bytes_gauge(entries.bytes);
        }
        None
    }

    /// Keep `served`, built from the bytes `fingerprint` names, evicting the least recently used
    /// entries until it fits. A body over an eighth of the budget is not kept.
    pub(crate) fn insert(&self, key: &str, form: Form, fingerprint: &str, served: Served) {
        let size = served.body.len();
        if size > self.budget / 8 {
            return;
        }
        let mut entries = self.entries.lock();
        let replaced = entries.map.put(
            (key.to_string(), form),
            Entry {
                fingerprint: fingerprint.to_string(),
                served,
            },
        );
        entries.bytes += size;
        if let Some(old) = replaced {
            entries.bytes -= old.served.body.len();
        }
        while entries.bytes > self.budget {
            let Some((_, evicted)) = entries.map.pop_lru() else {
                break;
            };
            entries.bytes -= evicted.served.body.len();
        }
        set_bytes_gauge(entries.bytes);
    }

    #[cfg(test)]
    pub(crate) fn bytes(&self) -> usize {
        self.entries.lock().bytes
    }

    /// Drop every entry, so the next request builds its body again.
    #[cfg(test)]
    pub(crate) fn clear(&self) {
        let mut entries = self.entries.lock();
        entries.map.clear();
        entries.bytes = 0;
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.lock().map.len()
    }
}

fn set_bytes_gauge(bytes: usize) {
    crate::metrics::NPM_DOCUMENT_CACHE_BYTES.set(i64::try_from(bytes).unwrap_or(i64::MAX));
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn served(len: usize) -> Served {
        Served {
            body: Bytes::from(vec![b'x'; len]),
            content_type: "application/json",
        }
    }

    #[test]
    fn a_hit_needs_the_same_fingerprint() {
        let cache = DocumentCache::new(1024);
        cache.insert(
            "npm/a/upstream/packument.json",
            Form::Full,
            "p1",
            served(10),
        );

        assert!(cache
            .get("npm/a/upstream/packument.json", Form::Full, "p1")
            .is_some());
        assert!(cache
            .get("npm/a/upstream/packument.json", Form::Abbreviated, "p1")
            .is_none());
        // Another fingerprint means the stored bytes changed: the entry is dropped, not served.
        assert!(cache
            .get("npm/a/upstream/packument.json", Form::Full, "p2")
            .is_none());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.bytes(), 0);
    }

    #[test]
    fn the_least_recently_used_entry_goes_first() {
        let cache = DocumentCache::new(800);
        cache.insert("a", Form::Full, "p", served(100));
        cache.insert("b", Form::Full, "p", served(100));
        assert!(cache.get("a", Form::Full, "p").is_some());
        // Eight 100-byte bodies fill the budget; the ninth evicts the least recently used, b.
        for key in ["c", "d", "e", "f", "g", "h", "i"] {
            cache.insert(key, Form::Full, "p", served(100));
        }
        assert!(cache.get("b", Form::Full, "p").is_none());
        assert!(cache.get("a", Form::Full, "p").is_some());
        assert_eq!(cache.bytes(), 800);
    }

    #[test]
    fn a_body_over_an_eighth_of_the_budget_is_not_kept() {
        let cache = DocumentCache::new(800);
        cache.insert("big", Form::Full, "p", served(101));
        assert_eq!(cache.len(), 0);
        cache.insert("fits", Form::Full, "p", served(100));
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn replacing_an_entry_counts_its_bytes_once() {
        let cache = DocumentCache::new(800);
        cache.insert("a", Form::Full, "p1", served(100));
        cache.insert("a", Form::Full, "p2", served(50));
        assert_eq!(cache.bytes(), 50);
        assert!(cache.get("a", Form::Full, "p2").is_some());
    }
}

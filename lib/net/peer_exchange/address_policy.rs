//! Address scope filtering and subnet grouping for peer exchange.

use std::net::{IpAddr, SocketAddr};

use crate::{net::CanonicalSocketAddr, types::Network};

/// A [`CanonicalSocketAddr`] that may be exchanged over peer discovery.
///
/// Only public unicast addresses are allowed, except loopback addresses
/// exchanged with another loopback `exchange_peer` (or loaded locally when
/// `exchange_peer` is `None`) on regtest. `exchange_peer` is also excluded
/// from receiving its own address.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(transparent)]
pub(in crate::net) struct ExchangeableSocketAddr(CanonicalSocketAddr);

impl From<ExchangeableSocketAddr> for CanonicalSocketAddr {
    fn from(addr: ExchangeableSocketAddr) -> Self {
        addr.0
    }
}

impl From<ExchangeableSocketAddr> for SocketAddr {
    fn from(addr: ExchangeableSocketAddr) -> Self {
        addr.0.socket_addr()
    }
}

impl ExchangeableSocketAddr {
    fn new(
        network: Network,
        exchange_peer: Option<CanonicalSocketAddr>,
        candidate: CanonicalSocketAddr,
    ) -> Option<Self> {
        if candidate.port() == 0
            || exchange_peer.is_some_and(|peer| peer == candidate)
        {
            return None;
        }
        let allowed = match candidate.ip() {
            ip if ip.is_loopback() => {
                let allow_loopback = match network {
                    Network::Regtest => true,
                    Network::Forknet | Network::Mainnet | Network::Signet => {
                        false
                    }
                };
                allow_loopback
                    && exchange_peer.is_none_or(|peer| peer.ip().is_loopback())
            }
            IpAddr::V4(ip) => {
                // `Ipv4Addr::is_global`, `is_shared`, `is_benchmarking`, and
                // `is_reserved` are currently unstable (rust-lang/rust#27709).
                !ip.is_private()
                    && !ip.is_link_local()
                    && !ip.is_documentation()
                    && !ip.is_multicast()
                    && !ip.is_broadcast()
                    && !matches!(
                        ip.octets(),
                        [0 | 240..=255, ..] // "this network" and reserved
                            | [100, 64..=127, ..] // shared address space
                            | [192, 0, 0, _] // IETF protocol assignments
                            | [192, 88, 99, _] // 6to4 relay
                            | [198, 18 | 19, ..] // benchmarking
                    )
            }
            IpAddr::V6(ip) => {
                // `Ipv6Addr::is_global`, `is_unicast_global`,
                // `is_documentation`, and `is_benchmarking` are currently
                // unstable (rust-lang/rust#27709).
                // Global unicast (2000::/3), excluding special-purpose,
                // documentation (RFC 3849, RFC 9637), and 6to4 prefixes.
                matches!(ip.segments(), [0x2000..=0x3fff, ..])
                    && !matches!(
                        ip.segments(),
                        [0x2001, 0..=0x1ff | 0xdb8, ..]
                            | [0x2002, ..]
                            | [0x3fff, 0..=0xfff, ..]
                    )
            }
        };
        allowed.then_some(Self(candidate))
    }

    pub(in crate::net) fn for_peer(
        network: Network,
        exchange_peer: CanonicalSocketAddr,
        candidate: CanonicalSocketAddr,
    ) -> Option<Self> {
        Self::new(network, Some(exchange_peer), candidate)
    }

    pub(in crate::net) fn validate(
        network: Network,
        candidate: CanonicalSocketAddr,
    ) -> Option<Self> {
        Self::new(network, None, candidate)
    }

    pub(in crate::net) fn canonical_socket_addr(self) -> CanonicalSocketAddr {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::net) enum NetGroup {
    Ipv4Prefix([u8; 2]),
    Ipv6Prefix([u16; 2]),
}

impl NetGroup {
    /// Returns the subnet group for non-loopback addresses, or `None` for
    /// loopback addresses (regtest only), which are exempt from per-subnet
    /// limits.
    pub(in crate::net) fn from_addr(addr: CanonicalSocketAddr) -> Option<Self> {
        let ip = addr.ip();
        if ip.is_loopback() {
            return None;
        }
        Some(match ip {
            IpAddr::V4(v4) => {
                let [a, b, ..] = v4.octets();
                Self::Ipv4Prefix([a, b])
            }
            IpAddr::V6(v6) => {
                let [a, b, ..] = v6.segments();
                Self::Ipv6Prefix([a, b])
            }
        })
    }
}

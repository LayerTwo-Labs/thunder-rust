//! Canonical socket/peer addresses, IP family support, and DNS resolution.

use std::{
    collections::HashSet,
    net::{IpAddr, SocketAddr},
};

use hickory_resolver::TokioResolver;
use serde::{Deserialize, Serialize};

use crate::{
    net::error,
    types::net::{PeerAddress, ResolvedPeerAddress},
};

/// A [`SocketAddr`] whose IP address has been canonicalized via
/// [`IpAddr::to_canonical`].
#[derive(
    Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize,
)]
#[serde(transparent)]
#[repr(transparent)]
pub(in crate::net) struct CanonicalSocketAddr(SocketAddr);

impl CanonicalSocketAddr {
    pub(in crate::net) fn new(addr: SocketAddr) -> Self {
        Self(SocketAddr::new(addr.ip().to_canonical(), addr.port()))
    }

    pub(in crate::net) fn ip(self) -> IpAddr {
        self.0.ip()
    }

    pub(in crate::net) fn port(self) -> u16 {
        self.0.port()
    }

    pub(in crate::net) fn socket_addr(self) -> SocketAddr {
        self.0
    }
}

impl<'de> Deserialize<'de> for CanonicalSocketAddr {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        SocketAddr::deserialize(deserializer).map(Self::new)
    }
}

impl std::fmt::Display for CanonicalSocketAddr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl From<SocketAddr> for CanonicalSocketAddr {
    fn from(addr: SocketAddr) -> Self {
        Self::new(addr)
    }
}

impl From<CanonicalSocketAddr> for SocketAddr {
    fn from(addr: CanonicalSocketAddr) -> Self {
        addr.0
    }
}

/// A [`PeerAddress`] whose IP host (if any) has been canonicalized so
/// IPv4-mapped IPv6 addresses are stored as IPv4.
#[derive(Clone, Debug, Eq, Hash, PartialEq, Serialize)]
#[serde(transparent)]
#[repr(transparent)]
pub(in crate::net) struct CanonicalPeerAddress(PeerAddress);

impl CanonicalPeerAddress {
    pub(in crate::net) fn new(addr: PeerAddress) -> Self {
        let host = match addr.host {
            url::Host::Domain(domain) => url::Host::Domain(domain),
            url::Host::Ipv4(ip) => url::Host::Ipv4(ip),
            url::Host::Ipv6(ip) => match ip.to_ipv4_mapped() {
                Some(v4) => url::Host::Ipv4(v4),
                None => url::Host::Ipv6(ip),
            },
        };
        Self(PeerAddress {
            host,
            port: addr.port,
        })
    }

    pub(in crate::net) fn from_resolved(addr: &ResolvedPeerAddress) -> Self {
        Self::new(addr.as_peer_address().to_owned())
    }

    pub(in crate::net) fn host(&self) -> &url::Host<String> {
        &self.0.host
    }

    pub(in crate::net) fn as_peer_address(&self) -> &PeerAddress {
        &self.0
    }

    pub(in crate::net) fn into_peer_address(self) -> PeerAddress {
        self.0
    }
}

impl<'de> Deserialize<'de> for CanonicalPeerAddress {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        PeerAddress::deserialize(deserializer).map(Self::new)
    }
}

impl std::fmt::Display for CanonicalPeerAddress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}

impl From<CanonicalSocketAddr> for CanonicalPeerAddress {
    fn from(addr: CanonicalSocketAddr) -> Self {
        Self(PeerAddress::from(addr))
    }
}

impl From<PeerAddress> for CanonicalPeerAddress {
    fn from(addr: PeerAddress) -> Self {
        Self::new(addr)
    }
}

impl From<CanonicalPeerAddress> for PeerAddress {
    fn from(addr: CanonicalPeerAddress) -> Self {
        addr.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::net) enum IpFamilies {
    DualStack,
    Ipv4Only,
    Ipv6Only,
}

impl IpFamilies {
    pub(in crate::net) fn supports_ip(self, ip: IpAddr) -> bool {
        match self {
            Self::DualStack => true,
            Self::Ipv4Only => ip.is_ipv4(),
            Self::Ipv6Only => ip.is_ipv6(),
        }
    }

    pub(in crate::net) fn supports(self, addr: CanonicalSocketAddr) -> bool {
        self.supports_ip(addr.ip())
    }
}

pub(in crate::net) async fn resolve_peer_address_for_families<S>(
    dns_resolver: &TokioResolver,
    ip_families: IpFamilies,
    peer_addr: PeerAddress<S>,
) -> Result<ResolvedPeerAddress<S>, error::ResolvePeerAddress>
where
    S: std::fmt::Display,
    for<'a> &'a S: hickory_resolver::proto::rr::IntoName,
{
    let validate_static = |addr: SocketAddr| {
        let addr = CanonicalSocketAddr::new(addr).socket_addr();
        if addr.ip().is_unspecified() || !ip_families.supports_ip(addr.ip()) {
            Err(error::ResolvePeerAddress::UnsupportedPeerAddress(addr))
        } else {
            Ok(addr)
        }
    };
    match peer_addr.host {
        url::Host::Ipv4(ipv4) => Ok(ResolvedPeerAddress::Static(
            validate_static(SocketAddr::new(IpAddr::V4(ipv4), peer_addr.port))?,
        )),
        url::Host::Ipv6(ipv6) => Ok(ResolvedPeerAddress::Static(
            validate_static(SocketAddr::new(IpAddr::V6(ipv6), peer_addr.port))?,
        )),
        url::Host::Domain(domain) => {
            let mut seen = HashSet::new();
            let mut addrs: Vec<_> = dns_resolver
                .lookup_ip(&domain)
                .await
                .map_err(|err| error::ResolvePeerAddress::Net(Box::new(err)))?
                .into_iter()
                .map(|ip| ip.to_canonical())
                .filter(|ip| {
                    !ip.is_unspecified()
                        && ip_families.supports_ip(*ip)
                        && seen.insert(*ip)
                })
                .collect();
            if let Some(last_addr) = addrs.pop() {
                addrs.reverse();
                let addrs = nonempty::NonEmpty {
                    head: last_addr,
                    tail: addrs,
                };
                Ok(ResolvedPeerAddress::Domain {
                    port: peer_addr.port,
                    addrs,
                    domain,
                })
            } else {
                let domain = domain.to_string();
                tracing::warn!(%domain, "unable to resolve host");
                Err(error::ResolvePeerAddress::NoIpAddrs { domain })
            }
        }
    }
}

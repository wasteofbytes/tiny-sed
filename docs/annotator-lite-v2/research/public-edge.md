# HTTPS for one hostname on a DigitalOcean Droplet

Use one Traefik instance with a [file provider](https://doc.traefik.io/traefik/reference/routing-configuration/other-providers/file/) and a fixed upstream such as `http://app:3000`. Substitute the application's actual container port. [Compose service names](https://docs.docker.com/compose/how-tos/networking/) survive container replacement even when IP addresses change. This keeps the Docker socket out of the public proxy.

**Anyone who can listen can still replace a label.** A single valid write fits within any useful request limit. HTTPS protects traffic in transit. Restricting who can change existing labels would require a change to the anonymous write policy and [server-side authorization on every write](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html#validate-the-permissions-on-every-request).

## Network and routing

- Point the hostname's A record at the Droplet. Publish AAAA only if IPv6 reaches the same proxy. [Let's Encrypt prefers IPv6](https://letsencrypt.org/docs/ipv6-support/) and a wrong response can prevent validation.
- Apply a [DigitalOcean Cloud Firewall](https://docs.digitalocean.com/products/networking/firewalls/how-to/configure-rules/) allowing public TCP 80 and 443 on the advertised addresses. Restrict SSH to administrator sources. Preserve DNS resolution and [outbound TCP 443 for ACME](https://letsencrypt.org/docs/integration-guide/#firewall-configuration).
- Publish only Traefik's two web ports. Leave the [dashboard and API](https://doc.traefik.io/traefik/reference/install-configuration/api-dashboard/) disabled. Give Traefik and the app one shared network. Give the app and database a second [internal network](https://docs.docker.com/compose/how-tos/networking/#internal-networks). Omit `ports` from both app and database. [Published ports](https://docs.docker.com/engine/network/port-publishing/) can expose them externally and [bypass UFW](https://docs.docker.com/engine/network/packet-filtering-firewalls/#docker-and-ufw).
- Configure [entry points](https://doc.traefik.io/traefik/reference/install-configuration/entrypoints/) `web` on 80 and `websecure` on 443. Redirect HTTP to HTTPS. In the routing file, bind one router to `websecure` with ``Host(`listen.example.org`)``, the app service and [`tls.certResolver`](https://doc.traefik.io/traefik/reference/routing-configuration/http/tls/overview/) set to the resolver name. The host rule supplies the certificate name.
- If services need automatic discovery, [restrict Docker API access](https://doc.traefik.io/traefik/reference/install-configuration/providers/docker/#docker-api-access) because unrestricted access puts the host at risk. Set `providers.docker.exposedByDefault=false`. Enable only the app with `traefik.enable=true` and specify its shared network and [internal port label](https://doc.traefik.io/traefik/reference/routing-configuration/other-providers/docker/).

## Issuance and renewal

Define the [ACME resolver](https://doc.traefik.io/traefik/reference/install-configuration/tls/certificate-resolvers/acme/) at startup with a registration email, writable storage and `httpChallenge.entryPoint=web`. Keep port 80 reachable for [HTTP-01](https://letsencrypt.org/docs/challenge-types/#http-01-challenge) through renewals. Traefik supports the redirect and renews automatically. Monitor expiry and renewal errors.

Keep [`acme.json` at mode 0600 with one writer](https://doc.traefik.io/traefik/v3.1/https/acme/#storage) in a dedicated named volume. Reuse it across replacements. [`docker compose down -v`](https://docs.docker.com/reference/cli/docker/compose/down/) removes Compose-managed volumes and losing certificate state can [trigger issuance limits](https://letsencrypt.org/docs/integration-guide/).

## Proxy trust and write limits

For direct internet traffic, leave [`forwardedHeaders.insecure`](https://doc.traefik.io/traefik/reference/install-configuration/entrypoints/) off and `trustedIPs` empty. The app should trust proxy metadata only from Traefik. Strip client-supplied `Forwarded` if the app consumes it. Traefik passes that header through unchanged.

On label writes, set a positive per-address [rate and burst limit](https://doc.traefik.io/traefik/reference/routing-configuration/http/middlewares/ratelimit/) and set [`buffering.maxRequestBodyBytes`](https://doc.traefik.io/traefik/reference/routing-configuration/http/middlewares/buffering/) above the largest valid payload. Keep buffering off audio routes so playback can stream. Shared IPs share a quota.

## Staging checks

1. Validate offline with [`docker compose config --quiet`](https://docs.docker.com/reference/cli/docker/compose/config/). Check the merged port mappings and network memberships locally.
2. On an authorized test host, set `acme.caServer` to the [Let's Encrypt staging directory](https://letsencrypt.org/docs/staging-environment/) and use separate certificate storage. Expect an untrusted staging chain. Check the redirect, certificate hostname and issuer, rejection of unrelated hosts, and that app and database ports are unreachable externally.
3. Recreate Traefik with the same volume and verify the certificate serial survives. Test clip playback, an ordinary write to disposable data, HTTP 413 for an oversized body and [HTTP 429 for excessive requests](https://github.com/traefik/traefik/blob/master/pkg/middlewares/ratelimiter/rate_limiter.go). A forged forwarding header should leave the quota unchanged.
4. For production, restore the default CA and select production storage. Verify the hostname and chain using normal client trust.

# Account security

## Two-factor authentication

Every Tidewell account can turn on two-factor authentication under Profile > Security. We
support authenticator apps that generate time-based one-time codes and hardware security keys
that use WebAuthn, such as YubiKeys. Text message codes are not offered because SIM swap
attacks make them easy to steal. When you enable it you get ten recovery codes; each works
once, so store them somewhere safe and offline.

## Single sign-on

Business and Enterprise workspaces can require single sign-on through any SAML 2.0 or OpenID
Connect identity provider, including Okta, Microsoft Entra ID and Google Workspace. With SSO
enforced, passwords are disabled for members and accounts are created on first login.
Removing a person in the identity provider signs them out of Tidewell within five minutes when
SCIM provisioning is enabled.

## Passwords and sessions

Passwords need at least 12 characters and are checked against known breached passwords. They
are stored as Argon2id hashes. Sessions expire after 30 days without activity, and admins can
sign out every device of a member from the Members page.

## Reporting a vulnerability

Security researchers can report issues to security@tidewell.example. We reply within two
business days and do not take legal action against good-faith research.

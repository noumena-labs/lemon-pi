# Application profiles

The intended future artifact is:

```text
model + application constraints + stable system/tool state
      + grammars + specialized execution
      = application profile / UMA
```

Pi is the first intended proof. V1 implements fingerprints and compatibility
matching only; it neither loads nor executes specialized artifacts.

`ApplicationProfile` contains application (`pi`), name, profileVersion (`1`),
model, optional runtime version, context fingerprint, and optional capability
claims. Capability claims in a manifest never enable runtime features.

`createContextFingerprint` uses SHA-256 over exact UTF-8 system text and
canonical JSON tool definitions. Object keys are sorted recursively; array order
is retained because this is an exact-match scheme. Tool names, descriptions,
schemas and ordering all participate. System whitespace is meaningful.

`resolveApplicationProfile` requires exact model and fingerprint matches,
supported application/profile version, and runtime version when constrained.
No match or multiple matches returns generic with no selected profile. A unique
match is still reported as generic with `specialized: false` in this release.

Future behavior, only when the native API supports it:

```text
Pi Context → fingerprint
              ├── exact compatible profile → specialized Warp path
              └── mismatch                 → generic Warp path
```

Never execute a pre-baked/specialized profile against mismatched application
state. Recompute matching per request; tool changes can occur between turns.

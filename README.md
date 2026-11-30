<img src=".github/icon.png" alt="" width="96" align="right">

# aaspire-mas
The multi-agent orchestrator of the line: product, order and resource agents that bid for process steps using the AASs' capabilities, on a small runtime of its own (`aaspire_mas`: agents, behaviours, conversations, a clock that can run simulated time, tracing; in-process or over Zenoh).

| Agent | What it does |
| --- | --- |
| Order agent | Takes an order (an `order` message, or `POST /orders`) and starts a product agent per unit |
| Product agent | Follows its product's recipe: a call for proposals per step to the resource agents, chooses, has the product carried there (the shuttles bid too), accepts, waits for the result |
| Resource agent | One per module and shuttle, from its AAS: proposes for the capabilities it offers, and where a skill is missing plans one (modplan) and creates it online (modsync) before it runs the step |

The resource agents run a skill over the module's OPC UA server ([modlink](https://github.com/AAU-AASPIRE/aaspire-tools),
`--executor opcua`), through the AAS server and the DMP (`--executor dmp`), or simulated.

```powershell
python -m pip install -e ".[test]"
python -m aaspire_mas --aas http://localhost:8081 --mqtt localhost:1883     # an agent per module, started on the AAS server's events; Zenoh on :7447
python -m pytest                                                            # with the aseptic line and the tools beside this repository
```

The broker runs in the lab stack ([deploy](https://github.com/AAU-AASPIRE/deploy), `aas/`).
One package, `aaspire_mas`: the runtime, `aaspire_mas.protocols` and the line's agents in `aaspire_mas.line`. Part of [AASPIRE](https://github.com/AAU-AASPIRE/aaspire).

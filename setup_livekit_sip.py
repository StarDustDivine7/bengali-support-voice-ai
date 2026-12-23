"""
setup_livekit_sip.py — Idempotently register the ThinkLab inbound SIP trunk
and dispatch rule in self-hosted LiveKit.

Usage:
  .venv/bin/python setup_livekit_sip.py
  .venv/bin/python setup_livekit_sip.py --allowed-cidr 172.21.0.0/16
"""

from __future__ import annotations

import argparse
import asyncio
import logging

from livekit import api as lkapi

from config import settings

logger = logging.getLogger(__name__)

TRUNK_NAME = "thinklab-asterisk-inbound"
RULE_NAME = "thinklab-dispatch-rule"


async def ensure_sip_routing(allowed_cidr: str) -> None:
    if not (settings.livekit_url and settings.livekit_api_key and settings.livekit_api_secret):
        raise SystemExit(
            "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET must be set in .env"
        )

    client = lkapi.LiveKitAPI(
        url=settings.livekit_url,
        api_key=settings.livekit_api_key,
        api_secret=settings.livekit_api_secret,
    )
    try:
        # 1. Inbound SIP trunk (Asterisk -> LiveKit SIP)
        trunks_resp = await client.sip.list_inbound_trunk(
            lkapi.ListSIPInboundTrunkRequest()
        )
        trunk = next((t for t in trunks_resp.items if t.name == TRUNK_NAME), None)
        if trunk:
            trunk_id = trunk.sip_trunk_id
            logger.info(
                "Reusing existing inbound trunk: id=%s name=%s allowed=%s",
                trunk_id,
                trunk.name,
                list(trunk.allowed_addresses),
            )
        else:
            trunk = await client.sip.create_inbound_trunk(
                lkapi.CreateSIPInboundTrunkRequest(
                    trunk=lkapi.SIPInboundTrunkInfo(
                        name=TRUNK_NAME,
                        allowed_addresses=[allowed_cidr],
                    )
                )
            )
            trunk_id = trunk.sip_trunk_id
            logger.info(
                "Created inbound trunk: id=%s name=%s allowed=%s",
                trunk_id,
                trunk.name,
                [allowed_cidr],
            )

        # 2. Individual dispatch rule -> explicit agent dispatch
        rules_resp = await client.sip.list_dispatch_rule(
            lkapi.ListSIPDispatchRuleRequest()
        )
        target_agent = settings.livekit_agent_name
        existing_rule = None
        for r in rules_resp.items:
            agents = [a.agent_name for a in r.room_config.agents] if r.room_config else []
            if (
                r.name == RULE_NAME
                and trunk_id in list(r.trunk_ids)
                and target_agent in agents
            ):
                existing_rule = r
                break

        if existing_rule:
            logger.info(
                "Reusing existing dispatch rule: id=%s name=%s agent=%s",
                existing_rule.sip_dispatch_rule_id,
                existing_rule.name,
                target_agent,
            )
        else:
            rule = await client.sip.create_dispatch_rule(
                lkapi.CreateSIPDispatchRuleRequest(
                    name=RULE_NAME,
                    trunk_ids=[trunk_id],
                    rule=lkapi.SIPDispatchRule(
                        dispatch_rule_individual=lkapi.SIPDispatchRuleIndividual(
                            room_prefix="call-"
                        )
                    ),
                    room_config=lkapi.RoomConfiguration(
                        agents=[lkapi.RoomAgentDispatch(agent_name=target_agent)]
                    ),
                )
            )
            logger.info(
                "Created dispatch rule: id=%s name=%s agent=%s",
                rule.sip_dispatch_rule_id,
                rule.name,
                target_agent,
            )
    finally:
        await client.aclose()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Setup LiveKit SIP trunk & dispatch rule")
    parser.add_argument(
        "--allowed-cidr",
        default="0.0.0.0/0",
        help="CIDR allowed to send inbound SIP INVITEs (default: 0.0.0.0/0 for local dev)",
    )
    args = parser.parse_args()
    asyncio.run(ensure_sip_routing(args.allowed_cidr))


if __name__ == "__main__":
    main()

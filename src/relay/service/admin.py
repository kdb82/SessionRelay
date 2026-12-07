"""relay-admin: manage a service's teams and members (plan D15).

Run it where the service's database is reachable, normally on the server:

    relay-admin create-team <team>
    relay-admin add-member <team> <name>       prints the member's token once
    relay-admin remove-member <team> <name>    their token stops working at once
    relay-admin rotate-token <team> <name>     prints a new token once
    relay-admin list-members [<team>]

It reads DATABASE_URL and talks to the database directly. There is no admin endpoint on
the service: whoever can run this command manages the members. A token is printed only
when it is made, because the service keeps only its hash.
"""

import argparse
import os
import sys

import psycopg

from relay.service.store import HandoffStore, NameTaken, NotFound


def main(argv: list[str] | None = None, *, store: HandoffStore | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if store is None:
            dsn = os.environ.get("DATABASE_URL")
            if not dsn:
                return _fail("DATABASE_URL is not set")
            store = HandoffStore(dsn, None)  # member commands never embed anything
        print(args.run(store, args))
    except (NotFound, NameTaken) as error:
        return _fail(str(error))
    except psycopg.Error as error:
        # The driver's message can quote the connection string, so only its type is shown.
        return _fail(f"database problem ({type(error).__name__}). Is the service's database running and set up?")
    return 0


def run() -> None:
    sys.exit(main())


# --- private -------------------------------------------------------------------

def _create_team(store: HandoffStore, args) -> str:
    store.create_team(args.team)
    return f"Created team {args.team}."


def _add_member(store: HandoffStore, args) -> str:
    _, token = store.add_member(args.team, args.name)
    return f"Added {args.name} to team {args.team}.\n" + _show(token, "Their token")


def _remove_member(store: HandoffStore, args) -> str:
    store.remove_member(args.team, args.name)
    return (f"Removed {args.name} from team {args.team}. "
            "Their token no longer works; their handoffs stay with the team.")


def _rotate_token(store: HandoffStore, args) -> str:
    token = store.rotate_token(args.team, args.name)
    return f"{args.name}'s old token no longer works.\n" + _show(token, "Their new token")


def _list_members(store: HandoffStore, args) -> str:
    members = store.list_members(args.team)
    if not members:
        return "No members yet. Add one with: relay-admin add-member <team> <name>"
    width = max(len(m.team) for m in members)
    return "\n".join(f"{m.team:<{width}}  {m.name}" for m in members)


def _show(token: str, label: str) -> str:
    return f"{label}, shown only this once:\n\n    {token}\n\nThey set it in their environment as RELAY_TOKEN."


def _fail(message: str) -> int:
    print(f"relay-admin: {message}", file=sys.stderr)
    return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="relay-admin", description="Manage Session Relay teams and members")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, run, help_text: str, *, team: str = "required", member: bool = False) -> None:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("team", nargs=None if team == "required" else "?")
        if member:
            sub.add_argument("name")
        sub.set_defaults(run=run)

    command("create-team", _create_team, "create a team")
    command("add-member", _add_member, "add a member and print their token once", member=True)
    command("remove-member", _remove_member, "remove a member; their token stops working", member=True)
    command("rotate-token", _rotate_token, "replace a member's token and print the new one once", member=True)
    command("list-members", _list_members, "list members, of one team or all", team="optional")
    return parser

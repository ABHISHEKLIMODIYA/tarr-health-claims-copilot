"""Quick smoke test for Starr Health live SOAP sandbox (Login + GetPolicy)."""
from app.services.soap_client import get_soap_client


def main():
    client = get_soap_client()
    for pol_no in ["STH2400074", "STH2401147", "STH2402405"]:
        policy, ms = client.get_policy(pol_no)
        print(f"{pol_no} ({ms} ms): plan={policy['plan']} | member={policy['member_name']} | age={policy['age']} | SI={policy['sum_insured']} | start={policy['first_policy_start_date']}")


if __name__ == "__main__":
    main()

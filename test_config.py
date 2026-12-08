
import yaml

with open("config/config.yaml", "r") as file:
    config = yaml.safe_load(file)

print("Project:", config["project"]["name"])
print("Reporting Currency:", config["project"]["reporting_currency"])
print("Historical Period:", config["data"]["period"])

print("\nUS Stocks:")
print(config["assets"]["us_stocks"])

print("\nGold ETFs:")
print(config["assets"]["gold_etfs"])

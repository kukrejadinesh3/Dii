import json
from typing import List

from take_home_assignment.echo_edge_model import Account
from dataclasses import is_dataclass, dataclass

from take_home_assignment.entity_linking_task import EntityDetectionTaskBase, EntityDetectionTaskDummyExample2, \
    EntityDetectionTaskDummyExample1, EntityDetectionTaskDummyExample3


def load_accounts_for_learning(json_path: str) -> List[Account]:
    with open(json_path) as json_file:
        data = json.load(json_file)
        account = Account.from_dict(data)

        return [account]


def load_test_for_prediction(json_path: str) -> List[dict]:
    with open(json_path) as json_file:
        data = json.load(json_file)

    return data


def learn(targets: List[EntityDetectionTaskBase], entity: dataclass, seen=None, parent_account=None):
    if seen is None:
        seen = set()

    if is_dataclass(entity) and id(entity) not in seen:
        seen.add(id(entity))
        entity_doc = entity.to_dict()
        entity_doc["entity_type"] = entity.__class__.__name__
        if parent_account and "SF18_ID" not in entity_doc:
            entity_doc["SF18_ID"] = parent_account

        for target in targets:
            target.add_learning_document(entity_doc, id(entity))

        # Recursively process each attribute
        for attribute in entity.to_dict():
            value = getattr(entity, attribute)
            if is_dataclass(value) or (isinstance(value, list) and value and is_dataclass(value[0])):
                learn(targets, value, seen, entity_doc.get("SF18_ID"))
    elif isinstance(entity, list) and entity and is_dataclass(entity[0]):
        for item in entity:
            learn(targets, item, seen, parent_account)


if __name__ == "__main__":
    # Here is where is assign the actual task for evaluation
    targets: [EntityDetectionTaskBase] = [EntityDetectionTaskDummyExample1(),
                                          EntityDetectionTaskDummyExample2(),
                                          EntityDetectionTaskDummyExample3()]
    scores = [0 for _ in targets]

    json_path = './learning_example.json'
    accounts: List[Account] = load_accounts_for_learning(json_path)

    # Learn
    for i, account in enumerate(accounts):
        learn(targets, account)

    json_path = './predict_example.json'
    data = load_test_for_prediction(json_path)

    for test in data:
        for i, target in enumerate(targets):
            result = target.predict(test["sender"], test["recipients"], test["message"])
            # TODO Change this to build a new evaluation model
            if len(result) > 0 and result[0].account_id == test.get("expected_account"):
                score = 1
            else:
                score = 0

            scores[i] += score

    print(f"{'Task':<35}{'Score':>6}")

    # Iterate over the zipped lists of people and grades
    for target, score in zip(targets, scores):
        print(f"{target.__class__.__name__:<35}{score:>6}")
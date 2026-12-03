from datetime import timedelta
from prefect import serve

from pipeline_prefect import all_flow, train_flow, evaluate_flow


deployment_all = all_flow.to_deployment(
    name="ml-seattle-all",
    interval=timedelta(days=1),
)

deployment_train = train_flow.to_deployment(
    name="ml-seattle-train",
)

deployment_evaluate = evaluate_flow.to_deployment(
    name="ml-seattle-evaluate",
)


if __name__ == "__main__":
    serve(
        deployment_all,
        deployment_train,
        deployment_evaluate,
    )

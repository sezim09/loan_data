import joblib
from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel

model = joblib.load('model (6).pkl')
scaler = joblib.load('scaler (16).pkl')


loan_app = FastAPI()


class DSloanSchema(BaseModel):
    loan_id: float
    no_of_dependents: float
    education: str
    self_employed: str
    income_annum: float
    loan_amount: float
    loan_term: float
    cibil_score: float
    residential_assets_value: int
    commercial_assets_value: int
    luxury_assets_value:  int
    bank_asset_value: float


@loan_app.post('/Dsloan/')
async def predict(loan: DSloanSchema):
    data = loan.dict()

    education_data = data.pop('education')
    eication_value_1 = [1 if education_data == 'Not Graduate' else 0]

    self_employed_data = data.pop('self_employed')
    self_employed_value_1 = [1 if self_employed_data == 'Yes' else 0]

    features = list(data.values()) + eication_value_1 + self_employed_value_1
    scaled_data = scaler.transform([features])
    prod = model.predict(scaled_data)[0]
    return {"approved": prod}

if __name__ == '__main__':
    uvicorn.run(loan_app, host='127.0.0.1', port=8050)

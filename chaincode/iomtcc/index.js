'use strict';

const { Contract } = require('fabric-contract-api');

class IoMTContract extends Contract {

    async InitLedger(ctx) {
        console.log('Ledger initialized');
    }

    // id: unique string
    // jsonData: JSON string with IoMT fields + prediction
    async AddIoMTData(ctx, id, jsonData) {
        const parsed = JSON.parse(jsonData);
        const record = {
            ...parsed,
            timestamp: new Date().toISOString()
        };
        await ctx.stub.putState(id, Buffer.from(JSON.stringify(record)));
        return "Data stored on blockchain";
    }

    async GetAllData(ctx) {
        const iterator = await ctx.stub.getStateByRange('', '');
        const results = [];

        for await (const res of iterator) {
            results.push(JSON.parse(res.value.toString()));
        }

        return JSON.stringify(results);
    }
}

module.exports = IoMTContract;

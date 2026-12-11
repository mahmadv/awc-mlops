#****************************************************************************
# (C) Cloudera, Inc. 2020-2024
#  All rights reserved.
#
#  Applicable Open Source License: GNU Affero General Public License v3.0
#
#  NOTE: Cloudera open source products are modular software products
#  made up of hundreds of individual components, each of which was
#  individually copyrighted.  Each Cloudera open source product is a
#  collective work under U.S. Copyright Law. Your license to use the
#  collective work is as provided in your written agreement with
#  Cloudera.  Used apart from the collective work, this file is
#  licensed for your use pursuant to the open source license
#  identified above.
#
#  This code is provided to you pursuant a written agreement with
#  (i) Cloudera, Inc. or (ii) a third-party authorized to distribute
#  this code. If you do not have a written agreement with Cloudera nor
#  with an authorized and properly licensed third party, you do not
#  have any rights to access nor to use this code.
#
#  Absent a written agreement with Cloudera, Inc. ("Cloudera") to the
#  contrary, A) CLOUDERA PROVIDES THIS CODE TO YOU WITHOUT WARRANTIES OF ANY
#  KIND; (B) CLOUDERA DISCLAIMS ANY AND ALL EXPRESS AND IMPLIED
#  WARRANTIES WITH RESPECT TO THIS CODE, INCLUDING BUT NOT LIMITED TO
#  IMPLIED WARRANTIES OF TITLE, NON-INFRINGEMENT, MERCHANTABILITY AND
#  FITNESS FOR A PARTICULAR PURPOSE; (C) CLOUDERA IS NOT LIABLE TO YOU,
#  AND WILL NOT DEFEND, INDEMNIFY, NOR HOLD YOU HARMLESS FOR ANY CLAIMS
#  ARISING FROM OR RELATED TO THE CODE; AND (D)WITH RESPECT TO YOUR EXERCISE
#  OF ANY RIGHTS GRANTED TO YOU FOR THE CODE, CLOUDERA IS NOT LIABLE FOR ANY
#  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, PUNITIVE OR
#  CONSEQUENTIAL DAMAGES INCLUDING, BUT NOT LIMITED TO, DAMAGES
#  RELATED TO LOST REVENUE, LOST PROFITS, LOSS OF INCOME, LOSS OF
#  BUSINESS ADVANTAGE OR UNAVAILABILITY, OR LOSS OR CORRUPTION OF
#  DATA.
#
#  Original author(s): Paul de Fusco
#  (https://github.com/pdefusco/CML_MLOps_Logistics_Mlflow)
#  Adapted for Cloudera Anywhere Cloud (AWC) on GCP, Python 3.11.
#***************************************************************************/

"""
Step 1: Generate synthetic IoT fleet data into a per-user Iceberg table.

Run in a Workbench session (Run > Run All) or as a Job.
Requires the CONNECTION_NAME project environment variable.

WARNING: each run drops and recreates your own database
(logistics_mlops_<user>), so the table always starts fresh.
"""

from utils import IotDataGen, get_config


def main():
    config = get_config()
    print(f"User id:         {config.username}")
    print(f"Data Connection: {config.connection_name}")
    print(f"Target table:    {config.table_fqn}")

    datagen = IotDataGen(config)

    # 1. Spark session via the Data Connection
    spark = datagen.createSparkConnection()

    # 2. Generate data
    df = datagen.dataGen(spark)
    df = datagen.addCorrelatedColumn(df)

    # 3. Reset the participant's database
    datagen.dropDatabase(spark)
    datagen.createDatabase(spark)

    # 4. Write the Iceberg table
    datagen.createOrAppend(spark, df)

    # 5. Validate
    datagen.validateTable(spark)


if __name__ == "__main__":
    main()

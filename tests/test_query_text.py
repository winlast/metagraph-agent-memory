import asyncio

import pytest

from metagraph_memory import AsyncMetagraphClient
from metagraph_memory.models import CreateElementRequest, TypedLiteralDto
from metagraph_memory.query_text import compile_query


@pytest.mark.parametrize(
    "source",
    [
        'for $s in elements("Student") return {id: $other.Id}',
        'for $s in elements("Student") where $s.Course = 9223372036854775808 return {id:$s.Id}',
        'for $s in elements("Student") return {id: $s.Id, id: $s.Course}',
        'for $s in elements("Student") where $s.Course > 2 or $s.Course < 1 return {id:$s.Id}',
    ],
)
def test_text_subset_rejects_unsupported_forms(source):
    with pytest.raises(ValueError):
        compile_query(source)


def test_compile_request_and_project_at_a_revision(api):
    async def verify():
        async with AsyncMetagraphClient(api) as client:
            for name, course in (("Иван", 1), ("Анна", 2), ("Борис", 2)):
                created = await client.create_element(
                    CreateElementRequest(
                        type="Student",
                        attributes={
                            "Name": TypedLiteralDto(data_type="string", value=name),
                            "Course": TypedLiteralDto(data_type="int64", value=course),
                        },
                    )
                )
                if name == "Анна":
                    revision = created.revision
            result = await client.query_text(
                'for $s in elements("Student") where $s.Course >= 2 and $s.Name != "Иван"\n'
                "return {studentId: $s.Id, name: $s.Name}",
                revision=revision,
            )
            assert result.rows == [{"studentId": "Atom#2", "name": "Анна"}]
            assert result.revision == revision

    asyncio.run(verify())
